"""Build customer-level spending features and 90-day targets using PySpark.

The implementation aggregates raw transactions to customer-day grain before
joining them to customer snapshots. This reduces join volume when customers
have multiple transactions on the same day while preserving the existing
feature definitions and target windows.
"""

from datetime import date
from pyspark import StorageLevel

from pyspark.sql import functions as F


class FeatureEngineer:
    """Create snapshot features, labeled model data, and scoring features."""

    def __init__(self, spark, customers, transactions):
        self.spark = spark
        self.customers = customers
        self.transactions = transactions

        self.training_snapshot_dates = [
            f"{year}-{month:02d}-01"
            for year, start, end in [(2024, 4, 12), (2025, 1, 11)]
            for month in range(start, end + 1)
        ]
        self.gap_snapshot_dates = ["2025-12-01", "2026-01-01"]
        self.test_snapshot_dates = [
            f"2026-{month:02d}-01" for month in range(2, 10)
        ]
        self.scoring_snapshot_date = "2026-12-01"

        self.snapshot_split = {
            **{d: "TRAIN" for d in self.training_snapshot_dates},
            **{d: "GAP" for d in self.gap_snapshot_dates},
            **{d: "TEST" for d in self.test_snapshot_dates},
        }

        self.min_transaction_date = date(2024, 1, 1)
        self.max_transaction_date = date(2026, 11, 30)

    def validate_inputs(self):
        """Validate required columns, keys, duplicates and transaction dates."""
        required_customers = {
            "CUSTOMER_ID", "SIGNUP_DATE", "SEGMENT", "REGION",
            "AGE_BAND", "ACQUISITION_CHANNEL",
        }
        required_transactions = {
            "TRANSACTION_ID", "CUSTOMER_ID", "TRANSACTION_DATE", "AMOUNT",
            "TRANSACTION_TYPE", "TRANSACTION_STATUS", "MERCHANT_CATEGORY",
            "CHANNEL",
        }

        missing_customers = required_customers - set(self.customers.columns)
        missing_transactions = required_transactions - set(self.transactions.columns)
        if missing_customers:
            raise ValueError(
                f"Missing customer columns: {sorted(missing_customers)}"
            )
        if missing_transactions:
            raise ValueError(
                f"Missing transaction columns: {sorted(missing_transactions)}"
            )

        # Combine null-key checks into one scan per source.
        customer_nulls = (
            self.customers
            .filter(F.col("CUSTOMER_ID").isNull())
            .limit(1)
            .count()
        )
        transaction_nulls = (
            self.transactions
            .filter(
                F.col("TRANSACTION_ID").isNull()
                | F.col("CUSTOMER_ID").isNull()
                | F.col("TRANSACTION_DATE").isNull()
            )
            .limit(1)
            .count()
        )

        # Exact uniqueness checks are retained. They require a distributed
        # aggregation, but avoid counting every duplicate group.
        customer_duplicates = (
            self.customers.groupBy("CUSTOMER_ID")
            .count()
            .filter(F.col("count") > 1)
            .limit(1)
            .count()
        )
        transaction_duplicates = (
            self.transactions.groupBy("TRANSACTION_ID")
            .count()
            .filter(F.col("count") > 1)
            .limit(1)
            .count()
        )

        date_range = self.transactions.agg(
            F.min(F.to_date("TRANSACTION_DATE")).alias("MIN_DATE"),
            F.max(F.to_date("TRANSACTION_DATE")).alias("MAX_DATE"),
        ).first()

        min_date, max_date = date_range["MIN_DATE"], date_range["MAX_DATE"]
        if min_date is None or max_date is None:
            raise ValueError("Transaction date range is empty.")

        checks = [
            (customer_nulls == 0, "Null CUSTOMER_ID found in customer table."),
            (transaction_nulls == 0, "Null transaction/customer key/date found."),
            (customer_duplicates == 0, "Expected one row per customer."),
            (transaction_duplicates == 0, "TRANSACTION_ID should be unique."),
            (min_date >= self.min_transaction_date,
             "Date range starts before documented history."),
            (max_date <= self.max_transaction_date,
             "Date range extends beyond documented history."),
        ]
        for passed, message in checks:
            if not passed:
                raise AssertionError(message)

        print("All extraction checks passed.")

    def standardize_inputs(self):
        """Select and normalize only columns needed by feature engineering."""
        self.customer_base = self.customers.select(
            "CUSTOMER_ID",
            F.to_date("SIGNUP_DATE").alias("SIGNUP_DATE"),
            "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL",
        )

        self.transaction_base = self.transactions.select(
            "TRANSACTION_ID",
            "CUSTOMER_ID",
            F.to_date("TRANSACTION_DATE").alias("TRANSACTION_DATE"),
            F.col("AMOUNT").cast("double").alias("AMOUNT"),
            F.upper(F.trim(F.col("TRANSACTION_TYPE"))).alias("TRANSACTION_TYPE"),
            F.upper(F.trim(F.col("TRANSACTION_STATUS"))).alias(
                "TRANSACTION_STATUS"
            ),
        )

        # Aggregate once at customer-day grain. Transactions on the same day
        # are reduced before any snapshot range join.
        eligible_purchase = (
            (F.col("TRANSACTION_TYPE") == "PURCHASE")
            & (F.col("TRANSACTION_STATUS") == "COMPLETED")
            & (F.col("AMOUNT") > 0)
        )
        completed_refund = (
            F.col("TRANSACTION_TYPE").isin("REFUND", "REVERSAL")
            & (F.col("TRANSACTION_STATUS") == "COMPLETED")
        )

        self.daily_transactions = (
            self.transaction_base
            .groupBy("CUSTOMER_ID", "TRANSACTION_DATE")
            .agg(
                F.sum(F.when(eligible_purchase, F.col("AMOUNT"))
                      .otherwise(F.lit(0.0))).alias("PURCHASE_SPEND"),
                F.sum(F.when(eligible_purchase, 1).otherwise(0))
                 .alias("PURCHASE_COUNT"),
                F.max(F.when(eligible_purchase, F.col("AMOUNT")))
                 .alias("MAX_PURCHASE_AMOUNT"),
                F.sum(F.when(completed_refund, 1).otherwise(0))
                 .alias("REFUND_COUNT"),
                F.sum(F.when(F.col("TRANSACTION_STATUS") == "FAILED", 1)
                      .otherwise(0)).alias("FAILED_COUNT"),
                F.count("TRANSACTION_ID").alias("ATTEMPT_COUNT"),
            )
            .withColumn(
                "PURCHASE_DATE",
                F.when(F.col("PURCHASE_COUNT") > 0, F.col("TRANSACTION_DATE")),
            )
            .withColumn(
                "PURCHASE_MONTH",
                F.when(
                    F.col("PURCHASE_COUNT") > 0,
                    F.date_format("TRANSACTION_DATE", "yyyy-MM"),
                ),
            )
        )

    def create_snapshots(self):
        """Create customer-level records for each selected snapshot date."""
        all_dates = (
            self.training_snapshot_dates
            + self.gap_snapshot_dates
            + self.test_snapshot_dates
            + [self.scoring_snapshot_date]
        )

        self.snapshot_date_df = (
            self.spark.range(1)
            .select(
                F.explode(F.array(*[F.lit(d) for d in all_dates]))
                .alias("SNAPSHOT_DATE")
            )
            .withColumn("SNAPSHOT_DATE", F.to_date("SNAPSHOT_DATE"))
        )

        split_rows = [
            F.struct(
                F.lit(snapshot_date).alias("SNAPSHOT_DATE"),
                F.lit(split).alias("SPLIT"),
            )
            for snapshot_date, split in self.snapshot_split.items()
        ]
        split_df = (
            self.spark.range(1)
            .select(F.explode(F.array(*split_rows)).alias("row"))
            .select("row.SNAPSHOT_DATE", "row.SPLIT")
            .withColumn("SNAPSHOT_DATE", F.to_date("SNAPSHOT_DATE"))
        )

        self.snapshots = (
            self.customer_base
            .crossJoin(F.broadcast(self.snapshot_date_df))
            .filter(F.col("SIGNUP_DATE") < F.col("SNAPSHOT_DATE"))
            .withColumn("FEATURE_CUTOFF_DATE", F.date_sub("SNAPSHOT_DATE", 1))
            .withColumn("TARGET_START_DATE", F.col("SNAPSHOT_DATE"))
            .withColumn("TARGET_END_DATE", F.date_add("SNAPSHOT_DATE", 89))
            .join(F.broadcast(split_df), on="SNAPSHOT_DATE", how="left")
        )

    def build_features(self):
        """Aggregate customer-day activity into the existing snapshot features."""
        s = self.snapshots.alias("s")
        t = self.daily_transactions.alias("t")

        snapshot_tx = (
            s.join(
                t,
                on=(
                    (F.col("s.CUSTOMER_ID") == F.col("t.CUSTOMER_ID"))
                    & (F.col("t.TRANSACTION_DATE")
                       >= F.date_sub(F.col("s.FEATURE_CUTOFF_DATE"), 364))
                    & (F.col("t.TRANSACTION_DATE")
                       <= F.col("s.FEATURE_CUTOFF_DATE"))
                ),
                how="left",
            )
            .select(
                F.col("s.CUSTOMER_ID").alias("CUSTOMER_ID"),
                F.col("s.SNAPSHOT_DATE").alias("SNAPSHOT_DATE"),
                F.col("s.FEATURE_CUTOFF_DATE").alias("FEATURE_CUTOFF_DATE"),
                F.col("s.SIGNUP_DATE").alias("SIGNUP_DATE"),
                F.col("s.SEGMENT").alias("SEGMENT"),
                F.col("s.REGION").alias("REGION"),
                F.col("s.AGE_BAND").alias("AGE_BAND"),
                F.col("s.ACQUISITION_CHANNEL").alias("ACQUISITION_CHANNEL"),
                F.col("t.TRANSACTION_DATE").alias("TRANSACTION_DATE"),
                F.col("t.PURCHASE_SPEND").alias("PURCHASE_SPEND"),
                F.col("t.PURCHASE_COUNT").alias("PURCHASE_COUNT"),
                F.col("t.MAX_PURCHASE_AMOUNT").alias("MAX_PURCHASE_AMOUNT"),
                F.col("t.PURCHASE_DATE").alias("PURCHASE_DATE"),
                F.col("t.PURCHASE_MONTH").alias("PURCHASE_MONTH"),
                F.col("t.REFUND_COUNT").alias("REFUND_COUNT"),
                F.col("t.FAILED_COUNT").alias("FAILED_COUNT"),
                F.col("t.ATTEMPT_COUNT").alias("ATTEMPT_COUNT"),
            )
        )

        def sum_window(days, column, lower_offset=None):
            lower = days - 1 if lower_offset is None else lower_offset
            return F.sum(
                F.when(
                    F.col("TRANSACTION_DATE")
                    >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), lower),
                    F.col(column),
                ).otherwise(F.lit(0))
            )

        agg = (
            snapshot_tx
            .groupBy("CUSTOMER_ID", "SNAPSHOT_DATE")
            .agg(
                sum_window(30, "PURCHASE_SPEND").alias("SPEND_30D"),
                sum_window(90, "PURCHASE_SPEND").alias("SPEND_90D"),
                sum_window(180, "PURCHASE_SPEND").alias("SPEND_180D"),
                sum_window(365, "PURCHASE_SPEND").alias("SPEND_365D"),
                sum_window(30, "PURCHASE_COUNT").alias("TXN_COUNT_30D"),
                sum_window(90, "PURCHASE_COUNT").alias("TXN_COUNT_90D"),
                sum_window(180, "PURCHASE_COUNT").alias("TXN_COUNT_180D"),
                (
                    sum_window(90, "PURCHASE_SPEND")
                    / F.when(
                        sum_window(90, "PURCHASE_COUNT") > 0,
                        sum_window(90, "PURCHASE_COUNT"),
                    ).otherwise(F.lit(None))
                ).alias("AVG_TXN_AMOUNT_90D"),
                F.max(
                    F.when(
                        F.col("TRANSACTION_DATE")
                        >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89),
                        F.col("MAX_PURCHASE_AMOUNT"),
                    )
                ).alias("MAX_TXN_AMOUNT_90D"),
                F.max("PURCHASE_DATE").alias("LAST_PURCHASE_DATE"),
                F.countDistinct(
                    F.when(
                        (F.col("TRANSACTION_DATE")
                         >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 179))
                        & (F.col("PURCHASE_COUNT") > 0),
                        F.col("PURCHASE_MONTH"),
                    )
                ).alias("ACTIVE_MONTHS_LAST_6"),
                F.sum(
                    F.when(
                        (F.col("TRANSACTION_DATE")
                         >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 179))
                        & (F.col("TRANSACTION_DATE")
                           <= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 90)),
                        F.col("PURCHASE_SPEND"),
                    ).otherwise(F.lit(0.0))
                ).alias("SPEND_PRIOR_90D"),
                sum_window(90, "REFUND_COUNT").alias("REFUND_COUNT_90D"),
                sum_window(90, "FAILED_COUNT").alias("FAILED_COUNT_90D"),
                sum_window(90, "ATTEMPT_COUNT").alias("ATTEMPT_COUNT_90D"),
            )
        )

        base_columns = [
            "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE",
            "SIGNUP_DATE", "SEGMENT", "REGION", "AGE_BAND",
            "ACQUISITION_CHANNEL",
        ]
        feature_base = (
            self.snapshots.select(*base_columns)
            .join(agg, ["CUSTOMER_ID", "SNAPSHOT_DATE"], "left")
            .fillna({
                "SPEND_30D": 0.0, "SPEND_90D": 0.0, "SPEND_180D": 0.0,
                "SPEND_365D": 0.0, "TXN_COUNT_30D": 0, "TXN_COUNT_90D": 0,
                "TXN_COUNT_180D": 0, "ACTIVE_MONTHS_LAST_6": 0,
                "SPEND_PRIOR_90D": 0.0, "REFUND_COUNT_90D": 0,
                "FAILED_COUNT_90D": 0, "ATTEMPT_COUNT_90D": 0,
            })
            .withColumn(
                "DAYS_SINCE_LAST_PURCHASE",
                F.when(
                    F.col("LAST_PURCHASE_DATE").isNotNull(),
                    F.datediff("FEATURE_CUTOFF_DATE", "LAST_PURCHASE_DATE"),
                ).otherwise(F.lit(None).cast("int")),
            )
            .withColumn(
                "SPEND_TREND_90D",
                (F.col("SPEND_90D") - F.col("SPEND_PRIOR_90D"))
                / (F.col("SPEND_PRIOR_90D") + 1.0),
            )
            .withColumn(
                "REFUND_RATE_90D",
                F.when(
                    F.col("TXN_COUNT_90D") > 0,
                    F.col("REFUND_COUNT_90D") / F.col("TXN_COUNT_90D"),
                ).otherwise(0.0),
            )
            .withColumn(
                "FAILED_TXN_RATE_90D",
                F.when(
                    F.col("ATTEMPT_COUNT_90D") > 0,
                    F.col("FAILED_COUNT_90D") / F.col("ATTEMPT_COUNT_90D"),
                ).otherwise(0.0),
            )
            .withColumn(
                "TENURE_DAYS",
                F.datediff("FEATURE_CUTOFF_DATE", "SIGNUP_DATE"),
            )
            .drop(
                "LAST_PURCHASE_DATE", "SPEND_PRIOR_90D",
                "REFUND_COUNT_90D", "FAILED_COUNT_90D", "ATTEMPT_COUNT_90D",
            )
        )

        feature_columns = [
            "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE",
            "SPEND_30D", "SPEND_90D", "SPEND_180D", "SPEND_365D",
            "TXN_COUNT_30D", "TXN_COUNT_90D", "TXN_COUNT_180D",
            "AVG_TXN_AMOUNT_90D", "MAX_TXN_AMOUNT_90D",
            "DAYS_SINCE_LAST_PURCHASE", "ACTIVE_MONTHS_LAST_6",
            "SPEND_TREND_90D", "REFUND_RATE_90D", "FAILED_TXN_RATE_90D",
            "TENURE_DAYS", "SEGMENT", "REGION", "AGE_BAND",
            "ACQUISITION_CHANNEL",
        ]
        self.snapshot_features = feature_base.select(*feature_columns)
        self.snapshot_features = self.snapshot_features.persist(StorageLevel.DISK_ONLY)

    def build_targets(self):
        """Create 90-day labels and feature-only scoring rows."""
        model_snapshots = self.snapshots.filter(
            F.col("SPLIT").isin("TRAIN", "TEST")
        )

        s = model_snapshots.select(
            "CUSTOMER_ID", "SNAPSHOT_DATE",
            "TARGET_START_DATE", "TARGET_END_DATE",
        ).alias("s")
        t = self.daily_transactions.alias("t")

        target_transactions = (
            s.join(
                t,
                on=(
                    (F.col("s.CUSTOMER_ID") == F.col("t.CUSTOMER_ID"))
                    & (F.col("t.TRANSACTION_DATE")
                       >= F.col("s.TARGET_START_DATE"))
                    & (F.col("t.TRANSACTION_DATE")
                       <= F.col("s.TARGET_END_DATE"))
                ),
                how="left",
            )
            .groupBy(
                F.col("s.CUSTOMER_ID").alias("CUSTOMER_ID"),
                F.col("s.SNAPSHOT_DATE").alias("SNAPSHOT_DATE"),
            )
            .agg(
                F.coalesce(
                    F.sum(F.col("t.PURCHASE_SPEND")), F.lit(0.0)
                ).alias("TARGET_SPEND_90D")
            )
        )

        snapshot_metadata = self.snapshots.select(
            "CUSTOMER_ID", "SNAPSHOT_DATE",
            "TARGET_START_DATE", "TARGET_END_DATE", "SPLIT",
        )
        self.training_data = (
            self.snapshot_features
            .join(snapshot_metadata, ["CUSTOMER_ID", "SNAPSHOT_DATE"], "inner")
            .filter(F.col("SPLIT").isin("TRAIN", "TEST"))
            .join(
                target_transactions,
                ["CUSTOMER_ID", "SNAPSHOT_DATE"],
                "left",
            )
            .withColumn(
                "TARGET_SPEND_90D",
                F.coalesce(F.col("TARGET_SPEND_90D"), F.lit(0.0)),
            )
        )

        self.scoring_features = self.snapshot_features.filter(
            F.col("SNAPSHOT_DATE")
            == F.to_date(F.lit(self.scoring_snapshot_date))
        )
        self.training_data = self.training_data.persist(StorageLevel.DISK_ONLY)
        self.scoring_features = self.scoring_features.persist(StorageLevel.DISK_ONLY)

    def validate_outputs(self):
        """Validate target boundaries, cutoffs, split values and leakage."""
        bad_target_windows = (
            self.training_data
            .filter(
                (F.datediff("TARGET_END_DATE", "TARGET_START_DATE") != 89)
                | (F.col("TARGET_START_DATE") != F.col("SNAPSHOT_DATE"))
            )
            .limit(1)
            .count()
        )
        bad_feature_cutoffs = (
            self.snapshot_features
            .filter(
                F.col("FEATURE_CUTOFF_DATE")
                != F.date_sub("SNAPSHOT_DATE", 1)
            )
            .limit(1)
            .count()
        )
        split_counts = {
            row["SPLIT"]: row["count"]
            for row in self.training_data.groupBy("SPLIT").count().collect()
        }

        assert bad_target_windows == 0, "Invalid target windows found."
        assert bad_feature_cutoffs == 0, "Invalid feature cutoffs found."
        assert "TARGET_SPEND_90D" not in self.scoring_features.columns, (
            "Scoring data must not contain a target."
        )
        assert set(split_counts) == {"TRAIN", "TEST"}, (
            f"Unexpected split values: {split_counts}"
        )
        assert self.training_data.columns != self.scoring_features.columns, (
            "Training and scoring datasets should differ by target/split metadata."
        )

        print("All boundary and leakage checks passed.")
        print("Rows by split (GAP excluded):", split_counts)
        print("Feature rows:", self.snapshot_features.count())
        print("Training rows:", self.training_data.count())
        print("Scoring rows:", self.scoring_features.count())

    def run(self):
        """Run the complete workflow and return three Spark DataFrames."""
        self.validate_inputs()
        self.standardize_inputs()
        self.create_snapshots()
        self.build_features()
        self.build_targets()
        self.validate_outputs()
        return (
            self.snapshot_features,
            self.training_data,
            self.scoring_features,
        )
