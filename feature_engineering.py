"""Build customer-level spending features and 90-day targets from PySpark data."""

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
        self.test_snapshot_dates = [f"2026-{month:02d}-01" for month in range(2, 10)]
        self.scoring_snapshot_date = "2026-12-01"

        self.snapshot_split = {
            **{date: "TRAIN" for date in self.training_snapshot_dates},
            **{date: "GAP" for date in self.gap_snapshot_dates},
            **{date: "TEST" for date in self.test_snapshot_dates},
        }

    # -------------------- Validate inputs --------------------
    def validate_inputs(self):
        """Check required columns and basic key/date quality."""
        required_customers = {
            "CUSTOMER_ID", "SIGNUP_DATE", "SEGMENT", "REGION",
            "AGE_BAND", "ACQUISITION_CHANNEL",
        }
        required_transactions = {
            "TRANSACTION_ID", "CUSTOMER_ID", "TRANSACTION_DATE", "AMOUNT",
            "TRANSACTION_TYPE", "TRANSACTION_STATUS", "MERCHANT_CATEGORY", "CHANNEL",
        }
        missing_customers = required_customers - set(self.customers.columns)
        missing_transactions = required_transactions - set(self.transactions.columns)
        if missing_customers:
            raise ValueError(f"Missing customer columns: {sorted(missing_customers)}")
        if missing_transactions:
            raise ValueError(f"Missing transaction columns: {sorted(missing_transactions)}")

        customer_nulls = self.customers.filter(F.col("CUSTOMER_ID").isNull()).count()
        transaction_nulls = self.transactions.filter(
            F.col("TRANSACTION_ID").isNull() | F.col("CUSTOMER_ID").isNull()
        ).count()
        customer_duplicates = self.customers.groupBy("CUSTOMER_ID").count().filter(F.col("count") > 1).count()
        transaction_duplicates = self.transactions.groupBy("TRANSACTION_ID").count().filter(F.col("count") > 1).count()
        date_range = self.transactions.agg(
            F.min(F.to_date("TRANSACTION_DATE")).alias("MIN_DATE"),
            F.max(F.to_date("TRANSACTION_DATE")).alias("MAX_DATE"),
        ).first()
        # data quality checks performed on the extracted data to ensure that the data is clean and ready for feature engineering.
        checks = [
            (customer_nulls == 0, "Null CUSTOMER_ID found in customer table."),
            (transaction_nulls == 0, "Null transaction/customer key found."),
            (customer_duplicates == 0, "Expected one row per customer."),
            (transaction_duplicates == 0, "TRANSACTION_ID should be unique."),
            (str(date_range["MIN_DATE"]) >= "2024-01-01", "Date range starts before documented history."),
            (str(date_range["MAX_DATE"]) <= "2026-11-30", "Date range extends beyond documented history."),
        ]
        for passed, message in checks:
            if not passed:
                raise AssertionError(message)
        print("All extraction checks passed.")

    # -------------------- Standardize inputs --------------------
    def standardize_inputs(self):
        """Select and normalize the columns used downstream."""
        self.customer_base = self.customers.select(
            "CUSTOMER_ID", F.to_date("SIGNUP_DATE").alias("SIGNUP_DATE"),
            "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL",
        )
        self.transaction_base = self.transactions.select(
            "TRANSACTION_ID", "CUSTOMER_ID",
            F.to_date("TRANSACTION_DATE").alias("TRANSACTION_DATE"),
            F.col("AMOUNT").cast("double").alias("AMOUNT"),
            F.upper(F.trim("TRANSACTION_TYPE")).alias("TRANSACTION_TYPE"),
            F.upper(F.trim("TRANSACTION_STATUS")).alias("TRANSACTION_STATUS"),
        )

    # -------------------- Create snapshot tables --------------------
    def create_snapshots(self):
        """Create customer-level records for each selected snapshot date."""
        all_dates = (
            self.training_snapshot_dates + self.gap_snapshot_dates
            + self.test_snapshot_dates + [self.scoring_snapshot_date]
        )
        self.snapshot_date_df = (
            self.spark.range(1)
            .select(F.explode(F.array(*[F.lit(date) for date in all_dates])).alias("SNAPSHOT_DATE"))
            .withColumn("SNAPSHOT_DATE", F.to_date("SNAPSHOT_DATE"))
        )
        split_rows = [F.struct(F.lit(date).alias("SNAPSHOT_DATE"), F.lit(split).alias("SPLIT"))
                      for date, split in self.snapshot_split.items()]
        split_df = (
            self.spark.range(1)
            .select(F.explode(F.array(*split_rows)).alias("row"))
            .select("row.SNAPSHOT_DATE", "row.SPLIT")
            .withColumn("SNAPSHOT_DATE", F.to_date("SNAPSHOT_DATE"))
        )
        self.snapshots = (
            self.customer_base.crossJoin(F.broadcast(self.snapshot_date_df))
            .filter(F.col("SIGNUP_DATE") < F.col("SNAPSHOT_DATE"))
            .withColumn("FEATURE_CUTOFF_DATE", F.date_sub("SNAPSHOT_DATE", 1))
            .withColumn("TARGET_START_DATE", F.col("SNAPSHOT_DATE"))
            .withColumn("TARGET_END_DATE", F.date_add("SNAPSHOT_DATE", 89))
            .join(F.broadcast(split_df), on="SNAPSHOT_DATE", how="left")
        )

    # -------------------- Build historical features --------------------
    def build_features(self):
        """Aggregate trailing transaction activity into customer snapshot features."""
        eligible_purchase = (
            (F.col("TRANSACTION_TYPE") == "PURCHASE")
            & (F.col("TRANSACTION_STATUS") == "COMPLETED")
            & (F.col("AMOUNT") > 0)
        )
        snapshot_tx = (
            self.snapshots.alias("s")
            .join(
                self.transaction_base.alias("t"),
                on=(
                    (F.col("s.CUSTOMER_ID") == F.col("t.CUSTOMER_ID"))
                    & (F.col("t.TRANSACTION_DATE") >= F.date_sub(F.col("s.FEATURE_CUTOFF_DATE"), 364))
                    & (F.col("t.TRANSACTION_DATE") <= F.col("s.FEATURE_CUTOFF_DATE"))
                ),
                how="left",
            )
            .select(
                *[F.col(f"s.{column}").alias(column) for column in [
                    "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE", "SIGNUP_DATE",
                    "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL",
                ]],
                *[F.col(f"t.{column}").alias(column) for column in [
                    "TRANSACTION_ID", "TRANSACTION_DATE", "AMOUNT", "TRANSACTION_TYPE", "TRANSACTION_STATUS",
                ]],
            )
            .withColumn("IS_ELIGIBLE_PURCHASE", eligible_purchase)
            .withColumn("IS_COMPLETED_REFUND", (F.col("TRANSACTION_TYPE") == "REFUND") & (F.col("TRANSACTION_STATUS") == "COMPLETED"))
            .withColumn("IS_FAILED_ATTEMPT", F.col("TRANSACTION_STATUS") == "FAILED")
            .withColumn("IS_REAL_ATTEMPT", F.col("TRANSACTION_ID").isNotNull())
        )

        def spend_sum(days):
            """Sum eligible purchase amounts over a trailing day window."""
            return F.sum(F.when(
                F.col("IS_ELIGIBLE_PURCHASE")
                & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), days - 1)),
                F.col("AMOUNT"),
            ).otherwise(F.lit(0.0)))

        def purchase_count(days):
            """Count eligible purchases over a trailing day window."""
            return F.sum(F.when(
                F.col("IS_ELIGIBLE_PURCHASE")
                & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), days - 1)),
                F.lit(1),
            ).otherwise(F.lit(0)))

        aggregates = snapshot_tx.groupBy("CUSTOMER_ID", "SNAPSHOT_DATE").agg(
            spend_sum(30).alias("SPEND_30D"), spend_sum(90).alias("SPEND_90D"),
            spend_sum(180).alias("SPEND_180D"), spend_sum(365).alias("SPEND_365D"),
            purchase_count(30).alias("TXN_COUNT_30D"), purchase_count(90).alias("TXN_COUNT_90D"),
            purchase_count(180).alias("TXN_COUNT_180D"),
            F.avg(F.when(
                F.col("IS_ELIGIBLE_PURCHASE") & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)),
                F.col("AMOUNT"),
            )).alias("AVG_TXN_AMOUNT_90D"),
            F.max(F.when(
                F.col("IS_ELIGIBLE_PURCHASE") & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)),
                F.col("AMOUNT"),
            )).alias("MAX_TXN_AMOUNT_90D"),
            F.max(F.when(F.col("IS_ELIGIBLE_PURCHASE"), F.col("TRANSACTION_DATE"))).alias("LAST_PURCHASE_DATE"),
            F.countDistinct(F.when(
                F.col("IS_ELIGIBLE_PURCHASE") & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 179)),
                F.date_format("TRANSACTION_DATE", "yyyy-MM"),
            )).alias("ACTIVE_MONTHS_LAST_6"),
            F.sum(F.when(F.col("IS_ELIGIBLE_PURCHASE") & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 179)) & (F.col("TRANSACTION_DATE") <= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 90)), F.col("AMOUNT")).otherwise(F.lit(0.0))).alias("SPEND_PRIOR_90D"),
            F.sum(F.when(F.col("IS_COMPLETED_REFUND") & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)), 1).otherwise(0)).alias("REFUND_COUNT_90D"),
            F.sum(F.when(F.col("IS_FAILED_ATTEMPT") & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)), 1).otherwise(0)).alias("FAILED_COUNT_90D"),
            F.sum(F.when(F.col("IS_REAL_ATTEMPT") & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)), 1).otherwise(0)).alias("ATTEMPT_COUNT_90D"),
        )

        base_columns = [
            "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE", "SIGNUP_DATE",
            "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL",
        ]
        feature_base = (
            self.snapshots.select(*base_columns)
            .join(aggregates, ["CUSTOMER_ID", "SNAPSHOT_DATE"], "left")
            .fillna({
                "SPEND_30D": 0.0, "SPEND_90D": 0.0, "SPEND_180D": 0.0, "SPEND_365D": 0.0,
                "TXN_COUNT_30D": 0, "TXN_COUNT_90D": 0, "TXN_COUNT_180D": 0,
                "ACTIVE_MONTHS_LAST_6": 0, "SPEND_PRIOR_90D": 0.0, "REFUND_COUNT_90D": 0,
                "FAILED_COUNT_90D": 0, "ATTEMPT_COUNT_90D": 0,
            })
            .withColumn("DAYS_SINCE_LAST_PURCHASE", F.when(F.col("LAST_PURCHASE_DATE").isNotNull(), F.datediff("FEATURE_CUTOFF_DATE", "LAST_PURCHASE_DATE")).otherwise(F.lit(None).cast("int")))
            .withColumn("SPEND_TREND_90D", (F.col("SPEND_90D") - F.col("SPEND_PRIOR_90D")) / (F.col("SPEND_PRIOR_90D") + 1.0))
            .withColumn("REFUND_RATE_90D", F.when(F.col("TXN_COUNT_90D") > 0, F.col("REFUND_COUNT_90D") / F.col("TXN_COUNT_90D")).otherwise(0.0))
            .withColumn("FAILED_TXN_RATE_90D", F.when(F.col("ATTEMPT_COUNT_90D") > 0, F.col("FAILED_COUNT_90D") / F.col("ATTEMPT_COUNT_90D")).otherwise(0.0))
            .withColumn("TENURE_DAYS", F.datediff("FEATURE_CUTOFF_DATE", "SIGNUP_DATE"))
            .drop("LAST_PURCHASE_DATE", "SPEND_PRIOR_90D", "REFUND_COUNT_90D", "FAILED_COUNT_90D", "ATTEMPT_COUNT_90D")
        )
        feature_columns = [
            "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE", "SPEND_30D", "SPEND_90D",
            "SPEND_180D", "SPEND_365D", "TXN_COUNT_30D", "TXN_COUNT_90D", "TXN_COUNT_180D",
            "AVG_TXN_AMOUNT_90D", "MAX_TXN_AMOUNT_90D", "DAYS_SINCE_LAST_PURCHASE",
            "ACTIVE_MONTHS_LAST_6", "SPEND_TREND_90D", "REFUND_RATE_90D", "FAILED_TXN_RATE_90D",
            "TENURE_DAYS", "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL",
        ]
        self.snapshot_features = feature_base.select(*feature_columns)

    # -------------------- Build 90-day targets --------------------
    def build_targets(self):
        """Create labels for train/test snapshots and feature-only scoring rows."""
        model_snapshots = self.snapshots.filter(F.col("SPLIT").isin("TRAIN", "TEST"))
        target_transactions = (
            model_snapshots.select("CUSTOMER_ID", "SNAPSHOT_DATE", "TARGET_START_DATE", "TARGET_END_DATE").alias("s")
            .join(
                self.transaction_base.alias("t"),
                on=(
                    (F.col("s.CUSTOMER_ID") == F.col("t.CUSTOMER_ID"))
                    & (F.col("t.TRANSACTION_DATE") >= F.col("s.TARGET_START_DATE"))
                    & (F.col("t.TRANSACTION_DATE") <= F.col("s.TARGET_END_DATE"))
                    & (F.col("t.TRANSACTION_TYPE") == "PURCHASE")
                    & (F.col("t.TRANSACTION_STATUS") == "COMPLETED")
                    & (F.col("t.AMOUNT") > 0)
                ),
                how="left",
            )
            .groupBy(F.col("s.CUSTOMER_ID").alias("CUSTOMER_ID"), F.col("s.SNAPSHOT_DATE").alias("SNAPSHOT_DATE"))
            .agg(F.coalesce(F.sum(F.col("t.AMOUNT")), F.lit(0.0)).alias("TARGET_SPEND_90D"))
        )
        self.training_data = (
            self.snapshot_features
            .join(self.snapshots.select("CUSTOMER_ID", "SNAPSHOT_DATE", "TARGET_START_DATE", "TARGET_END_DATE", "SPLIT"), ["CUSTOMER_ID", "SNAPSHOT_DATE"], "inner")
            .filter(F.col("SPLIT").isin("TRAIN", "TEST"))
            .join(target_transactions, ["CUSTOMER_ID", "SNAPSHOT_DATE"], "left")
            .withColumn("TARGET_SPEND_90D", F.coalesce("TARGET_SPEND_90D", F.lit(0.0)))
        )
        self.scoring_features = self.snapshot_features.filter(F.col("SNAPSHOT_DATE") == F.to_date(F.lit(self.scoring_snapshot_date)))

    # -------------------- Run quality checks --------------------
    def validate_outputs(self):
        """Check target boundaries, feature cutoffs, split membership, and scoring schema."""
        bad_target_windows = self.training_data.filter(
            (F.datediff("TARGET_END_DATE", "TARGET_START_DATE") != 89)
            | (F.col("TARGET_START_DATE") != F.col("SNAPSHOT_DATE"))
        ).count()
        bad_feature_cutoffs = self.snapshot_features.filter(
            F.col("FEATURE_CUTOFF_DATE") != F.date_sub("SNAPSHOT_DATE", 1)
        ).count()
        split_counts = {row["SPLIT"]: row["count"] for row in self.training_data.groupBy("SPLIT").count().collect()}

        assert bad_target_windows == 0, f"Invalid target windows: {bad_target_windows}"
        assert bad_feature_cutoffs == 0, f"Invalid feature cutoffs: {bad_feature_cutoffs}"
        assert "TARGET_SPEND_90D" not in self.scoring_features.columns, "Scoring data must not contain a target"
        assert set(split_counts) == {"TRAIN", "TEST"}, f"Unexpected split values: {split_counts}"
        print("All boundary and leakage checks passed.")
        print("Rows by split (GAP excluded):", split_counts)
        print("Feature rows:", self.snapshot_features.count())
        print("Training rows:", self.training_data.count())
        print("Scoring rows:", self.scoring_features.count())

    # -------------------- Run feature engineering --------------------
    def run(self):
        """Run the complete workflow and return its three output DataFrames."""
        self.validate_inputs()
        self.standardize_inputs()
        self.create_snapshots()
        self.build_features()
        self.build_targets()
        self.validate_outputs()
        return self.snapshot_features, self.training_data, self.scoring_features
