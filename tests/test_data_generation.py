import pandas as pd
import pytest

from data_generation import DataGenerator


def make_generator(tmp_path, **kwargs):
    defaults = dict(output_dir=tmp_path, n_customers=20, n_transactions=100, n_batches=5, seed=7)
    defaults.update(kwargs)
    return DataGenerator(**defaults)


def test_customer_generation_has_expected_schema_and_unique_ids(tmp_path):
    generator = make_generator(tmp_path)
    customers = generator.generate_customers()

    assert len(customers) == 20
    assert customers["CUSTOMER_ID"].is_unique
    assert customers["CUSTOMER_ID"].iloc[0] == "CUST000001"
    assert set(customers.columns) == {
        "CUSTOMER_ID", "SIGNUP_DATE", "SEGMENT", "REGION",
        "AGE_BAND", "ACQUISITION_CHANNEL",
    }
    assert customers["SIGNUP_DATE"].between(generator.data_start, generator.data_end).all()


def test_transaction_generation_has_expected_count_and_valid_customers(tmp_path):
    generator = make_generator(tmp_path)
    customers = generator.generate_customers()
    transactions = generator.generate_transactions(customers)

    assert len(transactions) == 100
    assert transactions["TRANSACTION_ID"].is_unique
    assert transactions["CUSTOMER_ID"].isin(customers["CUSTOMER_ID"]).all()
    assert transactions["TRANSACTION_DATE"].between(generator.data_start, generator.data_end).all()
    assert set(transactions["INGEST_BATCH_ID"].unique()) == {1, 2, 3, 4, 5}


def test_transaction_generation_rejects_non_divisible_batch_count(tmp_path):
    generator = make_generator(tmp_path, n_transactions=101, n_batches=5)
    customers = generator.generate_customers()

    with pytest.raises(ValueError, match="divisible"):
        generator.generate_transactions(customers)


def test_validation_rejects_transaction_for_unknown_customer(tmp_path):
    generator = make_generator(tmp_path)
    customers = generator.generate_customers()
    transactions = generator.generate_transactions(customers)
    transactions.loc[0, "CUSTOMER_ID"] = "UNKNOWN"

    with pytest.raises(ValueError, match="validation failed"):
        generator.validate_data(customers, transactions)


def test_save_data_writes_csv_and_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    generator = make_generator(tmp_path)
    customers = generator.generate_customers()
    transactions = generator.generate_transactions(customers)
    generator.save_data(customers, transactions)

    expected = [
        "CUSTOMER_MASTER.csv", "CUSTOMER_MASTER.parquet",
        "CUSTOMER_TRANSACTIONS_RAW.csv", "CUSTOMER_TRANSACTIONS_RAW.parquet",
    ]
    for filename in expected:
        assert (tmp_path / filename).is_file()

    loaded = pd.read_parquet(tmp_path / "CUSTOMER_MASTER.parquet")
    assert len(loaded) == len(customers)
