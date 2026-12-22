"""
data_generation.py

Generates sample customer and transaction data for the 90-day spend
forecasting POC, validates it, and saves it in CSV and Parquet formats.
"""

from pathlib import Path
import numpy as np
import pandas as pd


class DataGenerator:
    """Creating and save the sample customer and transaction tables."""

    def __init__(
        self,
        output_dir,
        n_customers=1_000_000,
        n_transactions=40_000_000,
        n_batches=5,
        seed=42,
    ):
        # Storing generation settings and output location.
        self.output_dir = Path(output_dir)
        self.n_customers = n_customers
        self.n_transactions = n_transactions
        self.n_batches = n_batches
        self.rng = np.random.default_rng(seed)

        self.data_start = pd.Timestamp("2024-01-01")
        self.data_end = pd.Timestamp("2026-11-30")

    def generate_customers(self):
        """Creating the customer master table."""
        customer_ids = np.array(
            [f"CUST{i:06d}" for i in range(1, self.n_customers + 1)]
        )

        signup_days = self.rng.integers(
            0,
            (self.data_end - self.data_start).days + 1,
            size=self.n_customers,
        )
        signup_dates = self.data_start + pd.to_timedelta(signup_days, unit="D")

        customers = pd.DataFrame(
            {
                "CUSTOMER_ID": customer_ids,
                "SIGNUP_DATE": signup_dates,
                "SEGMENT": self.rng.choice(
                    ["VALUE", "STANDARD", "PREMIUM"],
                    self.n_customers,
                    p=[0.65, 0.27, 0.08],
                ),
                "REGION": self.rng.choice(
                    ["NORTH", "SOUTH", "EAST", "WEST", "CENTRAL"],
                    self.n_customers,
                ),
                "AGE_BAND": self.rng.choice(
                    ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
                    self.n_customers,
                ),
                "ACQUISITION_CHANNEL": self.rng.choice(
                    ["ONLINE", "BRANCH", "REFERRAL", "PARTNER"],
                    self.n_customers,
                ),
            }
        )
        return customers

    def generate_transactions(self, customers):
        """Generating transactions in batches and combining them into one table."""
        if self.n_transactions % self.n_batches != 0:
            raise ValueError("Transaction count must be divisible by batch count.")

        customer_ids = customers["CUSTOMER_ID"].to_numpy()
        signup_lookup = customers.set_index("CUSTOMER_ID")["SIGNUP_DATE"]
        data_end = np.datetime64(self.data_end, "ns")
        batch_size = self.n_transactions // self.n_batches
        batches = []

        txn_types = ["PURCHASE", "REFUND", "REVERSAL", "FEE", "ADJUSTMENT"]
        txn_type_probs = [0.86, 0.07, 0.03, 0.02, 0.02]
        statuses = ["COMPLETED", "FAILED", "PENDING"]
        status_probs = [0.92, 0.05, 0.03]

        for batch_no in range(1, self.n_batches + 1):
            # Selecting customers and generating valid transaction dates.
            batch_customer_ids = self.rng.choice(
                customer_ids, size=batch_size, replace=True
            )
            customer_signup = signup_lookup.loc[batch_customer_ids].to_numpy(
                dtype="datetime64[ns]"
            )
            available_days = (
                (data_end - customer_signup)
                .astype("timedelta64[D]")
                .astype(int)
            )
            offsets = (
                self.rng.random(size=batch_size) * (available_days + 1)
            ).astype(int)
            txn_dates = customer_signup + offsets.astype("timedelta64[D]")

            # Generating transaction details and amounts.
            txn_types_batch = self.rng.choice(
                txn_types, size=batch_size, p=txn_type_probs
            )
            status_batch = self.rng.choice(
                statuses, size=batch_size, p=status_probs
            )
            amounts = np.round(
                self.rng.lognormal(mean=3.5, sigma=1.0, size=batch_size), 2
            )
            negative_mask = np.isin(
                txn_types_batch, ["REFUND", "REVERSAL"]
            )
            amounts[negative_mask] *= -1

            # Building one batch with the required transaction columns.
            batch = pd.DataFrame(
                {
                    "TRANSACTION_ID": [
                        f"TXN{(batch_no - 1) * batch_size + i:09d}"
                        for i in range(1, batch_size + 1)
                    ],
                    "CUSTOMER_ID": batch_customer_ids,
                    "TRANSACTION_DATE": txn_dates,
                    "TRANSACTION_TYPE": txn_types_batch,
                    "TRANSACTION_STATUS": status_batch,
                    "AMOUNT": amounts,
                    "MERCHANT_CATEGORY": self.rng.choice(
                        [
                            "GROCERY", "TRAVEL", "ELECTRONICS", "DINING",
                            "FUEL", "HEALTH", "OTHER",
                        ],
                        size=batch_size,
                    ),
                    "CHANNEL": self.rng.choice(
                        ["ONLINE", "IN_STORE", "MOBILE"], size=batch_size
                    ),
                    "INGEST_BATCH_ID": batch_no,
                }
            )
            batches.append(batch)
            print(f"Generated batch {batch_no}/{self.n_batches}: {len(batch):,} rows")

        return pd.concat(batches, ignore_index=True)

    def validate_data(self, customers, transactions):
        """Checking row counts, IDs, and transaction dates before saving."""
        signup_lookup = customers.set_index("CUSTOMER_ID")["SIGNUP_DATE"]

        checks = {
            "customer_count_correct": len(customers) == self.n_customers,
            "customer_ids_unique": customers["CUSTOMER_ID"].is_unique,
            "transaction_count_correct": len(transactions) == self.n_transactions,
            "transaction_ids_unique": transactions["TRANSACTION_ID"].is_unique,
            "transaction_customer_ids_exist": transactions["CUSTOMER_ID"].isin(
                customers["CUSTOMER_ID"]
            ).all(),
            "transaction_dates_within_range": transactions[
                "TRANSACTION_DATE"
            ].between(self.data_start, self.data_end).all(),
            "transaction_dates_on_or_after_signup": (
                transactions["TRANSACTION_DATE"].to_numpy()
                >= transactions["CUSTOMER_ID"].map(signup_lookup).to_numpy()
            ).all(),
        }

        for check_name, passed in checks.items():
            print(f"{check_name}: {'PASSED' if passed else 'FAILED'}")

        if not all(checks.values()):
            raise ValueError("Data validation failed. Files were not saved.")

    def save_data(self, customers, transactions):
        """Saving both tables as CSV and Parquet files."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        customers.to_csv(self.output_dir / "CUSTOMER_MASTER.csv", index=False)
        customers.to_parquet(
            self.output_dir / "CUSTOMER_MASTER.parquet",
            index=False,
            engine="pyarrow",
            compression="snappy",
        )
        transactions.to_csv(
            self.output_dir / "CUSTOMER_TRANSACTIONS_RAW.csv", index=False
        )
        transactions.to_parquet(
            self.output_dir / "CUSTOMER_TRANSACTIONS_RAW.parquet",
            index=False,
            engine="pyarrow",
            compression="snappy",
        )
        print(f"Data saved to: {self.output_dir}")

    def generate_and_save(self):
        """Executing the complete generation, validation, and saving process."""
        customers = self.generate_customers()
        transactions = self.generate_transactions(customers)
        self.validate_data(customers, transactions)
        self.save_data(customers, transactions)
        return customers, transactions
