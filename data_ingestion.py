"""
data_ingestion.py

Loads customer and transaction Parquet files into Snowflake.

Recreates the required tables, creates the internal stage if needed,
uploads the files, and loads the latest data into Snowflake.
Every run replaces the previous data, so row counts stay constant.
"""

import os
from pathlib import Path

import snowflake.connector
from dotenv import load_dotenv


# ------------- Project Configuration -------------

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CUSTOMER_FILE = RAW_DIR / "CUSTOMER_MASTER.parquet"
TRANSACTION_FILE = RAW_DIR / "CUSTOMER_TRANSACTIONS_RAW.parquet"


# ------------- Data Ingestion Class -------------


class DataIngestion:
    """Handles the complete Snowflake data ingestion process."""

    def __init__(self):
        """Initialize file paths and Snowflake object names."""
        self.customer_file = CUSTOMER_FILE
        self.transaction_file = TRANSACTION_FILE

        self.customer_table = "CUSTOMER_MASTER"
        self.transaction_table = "CUSTOMER_TRANSACTIONS_RAW"

        self.stage_name = "CUSTOMER_SPEND_RAW_STAGE"
        self.file_format = "CUSTOMER_SPEND_PARQUET_FORMAT"

        self.connection = None
        self.cursor = None

    # ------------- Validate Input Files -------------

    def validate_files(self):
        """Check that both Parquet files exist before ingestion."""
        for file_path in [self.customer_file, self.transaction_file]:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Missing file: {file_path}\n"
                    "Run the data generation step first."
                )

            size_mb = file_path.stat().st_size / (1024 ** 2)
            print(f"Found {file_path.name}: {size_mb:.2f} MB")

    # ------------- Connect to Snowflake -------------

    def connect(self):
        """Load credentials and establish a Snowflake connection."""
        load_dotenv(PROJECT_ROOT / ".env")

        required_vars = [
            "SNOWFLAKE_ACCOUNT",
            "SNOWFLAKE_USER",
            "SNOWFLAKE_PASSWORD",
            "SNOWFLAKE_WAREHOUSE",
            "SNOWFLAKE_DATABASE",
            "SNOWFLAKE_SCHEMA",
        ]

        missing = [name for name in required_vars if not os.getenv(name)]

        if missing:
            raise EnvironmentError(
                "Missing environment variables: "
                + ", ".join(missing)
                + "\nCheck the .env file in the project root."
            )

        connection_options = {
            "account": os.environ["SNOWFLAKE_ACCOUNT"],
            "user": os.environ["SNOWFLAKE_USER"],
            "password": os.environ["SNOWFLAKE_PASSWORD"],
            "warehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
            "database": os.environ["SNOWFLAKE_DATABASE"],
            "schema": os.environ["SNOWFLAKE_SCHEMA"],
        }

        if os.getenv("SNOWFLAKE_ROLE"):
            connection_options["role"] = os.environ["SNOWFLAKE_ROLE"]

        self.connection = snowflake.connector.connect(**connection_options)
        self.cursor = self.connection.cursor()

        print("Connected to Snowflake.")

        self.cursor.execute("""
            SELECT
                CURRENT_USER(),
                CURRENT_ROLE(),
                CURRENT_WAREHOUSE(),
                CURRENT_DATABASE(),
                CURRENT_SCHEMA()
        """)

        print("Connection details:", self.cursor.fetchone())

    # ------------- Create Tables and Stage -------------

    def create_tables_and_stage(self):
        """Recreate empty tables and prepare the stage and file format."""

        # CREATE OR REPLACE drops any existing table (and its rows),
        # so every run starts from an empty table.
        self.cursor.execute("""
            CREATE OR REPLACE TABLE CUSTOMER_MASTER (
                CUSTOMER_ID VARCHAR NOT NULL,
                SIGNUP_DATE DATE,
                SEGMENT VARCHAR,
                REGION VARCHAR,
                AGE_BAND VARCHAR,
                ACQUISITION_CHANNEL VARCHAR,
                CONSTRAINT PK_CUSTOMER_MASTER
                    PRIMARY KEY (CUSTOMER_ID)
            )
        """)

        self.cursor.execute("""
            CREATE OR REPLACE TABLE CUSTOMER_TRANSACTIONS_RAW (
                TRANSACTION_ID VARCHAR NOT NULL,
                CUSTOMER_ID VARCHAR NOT NULL,
                TRANSACTION_DATE DATE,
                AMOUNT NUMBER(12,2),
                TRANSACTION_TYPE VARCHAR,
                TRANSACTION_STATUS VARCHAR,
                MERCHANT_CATEGORY VARCHAR,
                CHANNEL VARCHAR,
                INGEST_BATCH_ID INTEGER,
                CONSTRAINT PK_CUSTOMER_TRANSACTIONS_RAW
                    PRIMARY KEY (TRANSACTION_ID)
            )
        """)

        # OR REPLACE and IF NOT EXISTS cannot be combined in Snowflake,
        # so use only IF NOT EXISTS for the stage and file format.
        self.cursor.execute(
            f"CREATE STAGE IF NOT EXISTS {self.stage_name}"
        )

        self.cursor.execute(f"""
            CREATE FILE FORMAT IF NOT EXISTS {self.file_format}
            TYPE = PARQUET
        """)

        print("Fresh empty tables, stage, and file format are ready.")

    # ------------- Upload Parquet Files -------------

    def upload_file(self, file_path):
        """Upload a Parquet file to the Snowflake internal stage."""
        # Convert the local path into a Snowflake-compatible file URI.
        file_uri = "file://" + file_path.resolve().as_posix()

        sql = (
            f"PUT '{file_uri}' "
            f"@{self.stage_name} "
            "AUTO_COMPRESS=FALSE OVERWRITE=TRUE"
        )

        self.cursor.execute(sql)
        result = self.cursor.fetchall()

        print(f"Uploaded {file_path.name}")

        return result

    # ------------- Load Customer Data -------------

    def load_customers(self):
        """Load customer records and convert signup timestamps to dates."""
        self.cursor.execute(f"""
            COPY INTO {self.customer_table}
            FROM (
                SELECT
                    $1:CUSTOMER_ID::VARCHAR,
                    TO_TIMESTAMP_NTZ(
                        $1:SIGNUP_DATE::NUMBER, 6
                    )::DATE,
                    $1:SEGMENT::VARCHAR,
                    $1:REGION::VARCHAR,
                    $1:AGE_BAND::VARCHAR,
                    $1:ACQUISITION_CHANNEL::VARCHAR
                FROM @{self.stage_name}/CUSTOMER_MASTER.parquet
                (FILE_FORMAT => '{self.file_format}')
            )
            ON_ERROR = ABORT_STATEMENT
            FORCE = TRUE
        """)

        result = self.cursor.fetchall()

        print("Customer data load result:")
        print(result)

    # ------------- Load Transaction Data -------------

    def load_transactions(self):
        """Load transaction records and convert timestamps to dates."""
        self.cursor.execute(f"""
            COPY INTO {self.transaction_table}
            FROM (
                SELECT
                    $1:TRANSACTION_ID::VARCHAR,
                    $1:CUSTOMER_ID::VARCHAR,
                    TO_TIMESTAMP_NTZ(
                        $1:TRANSACTION_DATE::NUMBER, 9
                    )::DATE,
                    $1:AMOUNT::NUMBER(12,2),
                    $1:TRANSACTION_TYPE::VARCHAR,
                    $1:TRANSACTION_STATUS::VARCHAR,
                    $1:MERCHANT_CATEGORY::VARCHAR,
                    $1:CHANNEL::VARCHAR,
                    $1:INGEST_BATCH_ID::INTEGER
                FROM @{self.stage_name}/CUSTOMER_TRANSACTIONS_RAW.parquet
                (FILE_FORMAT => '{self.file_format}')
            )
            ON_ERROR = ABORT_STATEMENT
            FORCE = TRUE
        """)

        result = self.cursor.fetchall()

        print("Transaction data load result:")
        print(result)

    # ------------- Validate Loaded Data -------------

    def validate_loaded_data(self):
        """Print row counts, check for duplicate keys, show samples."""
        self.cursor.execute("""
            SELECT
                'CUSTOMER_MASTER' AS TABLE_NAME,
                COUNT(*) AS ROW_COUNT
            FROM CUSTOMER_MASTER

            UNION ALL

            SELECT
                'CUSTOMER_TRANSACTIONS_RAW',
                COUNT(*)
            FROM CUSTOMER_TRANSACTIONS_RAW
        """)

        print("Loaded row counts:")
        print(self.cursor.fetchall())

        # Snowflake does not enforce PRIMARY KEY constraints,
        # so check for duplicates explicitly.
        self.cursor.execute(
            "SELECT COUNT(*), COUNT(DISTINCT CUSTOMER_ID) "
            "FROM CUSTOMER_MASTER"
        )
        total, distinct = self.cursor.fetchone()
        print(f"CUSTOMER_MASTER rows: {total}, distinct IDs: {distinct}")
        if total != distinct:
            raise ValueError(
                "Duplicate CUSTOMER_ID values found in CUSTOMER_MASTER."
            )

        self.cursor.execute(
            "SELECT COUNT(*), COUNT(DISTINCT TRANSACTION_ID) "
            "FROM CUSTOMER_TRANSACTIONS_RAW"
        )
        total, distinct = self.cursor.fetchone()
        print(
            f"CUSTOMER_TRANSACTIONS_RAW rows: {total}, "
            f"distinct IDs: {distinct}"
        )
        if total != distinct:
            raise ValueError(
                "Duplicate TRANSACTION_ID values found in "
                "CUSTOMER_TRANSACTIONS_RAW."
            )

        self.cursor.execute("SELECT * FROM CUSTOMER_MASTER LIMIT 5")
        print("Customer sample:")
        print(self.cursor.fetchall())

        self.cursor.execute(
            "SELECT * FROM CUSTOMER_TRANSACTIONS_RAW LIMIT 5"
        )
        print("Transaction sample:")
        print(self.cursor.fetchall())

    # ------------- Close Snowflake Connection -------------

    def close(self):
        """Close the cursor and Snowflake connection."""
        if self.cursor:
            self.cursor.close()
            self.cursor = None

        if self.connection:
            self.connection.close()
            self.connection = None

        print("Snowflake connection closed.")

    # ------------- Run Data Ingestion -------------

    def run(self):
        """Replace existing Snowflake data with the latest Parquet files."""
        try:
            self.validate_files()
            self.connect()

            # Recreates empty tables, so no old rows can remain.
            self.create_tables_and_stage()

            # Upload the latest Parquet files.
            self.upload_file(self.customer_file)
            self.upload_file(self.transaction_file)

            # Load the latest data into Snowflake.
            self.load_customers()
            self.load_transactions()

            # Verify row counts and duplicates.
            self.validate_loaded_data()

            print("Data ingestion completed successfully.")

        finally:
            self.close()


if __name__ == "__main__":
    DataIngestion().run()
