"""Phase 3 unit tests for CustomerSpendModel."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DateType, DoubleType

from modelling import (
    CustomerSpendModel, IDENTIFIER_COLUMNS, MODEL_FEATURES,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COL,
)


@pytest.fixture(scope="session")
def spark():
    session = (SparkSession.builder.master("local[2]")
               .appName("customer-spend-modelling-unit-tests")
               .config("spark.ui.enabled", "false")
               .config("spark.sql.shuffle.partitions", "2")
               .getOrCreate())
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def schema(include_target=True, include_split=True):
    fields = [StructField("CUSTOMER_ID", StringType(), False),
              StructField("SNAPSHOT_DATE", DateType(), False)]
    if include_split:
        fields.append(StructField("SPLIT", StringType(), True))
    fields += [StructField(c, DoubleType(), True) for c in NUMERIC_FEATURES]
    fields += [StructField(c, StringType(), True) for c in CATEGORICAL_FEATURES]
    if include_target:
        fields.append(StructField(TARGET_COL, DoubleType(), True))
    return StructType(fields)


def rows(include_target=True, split=True):
    result=[]
    for i in range(8):
        row={"CUSTOMER_ID": f"C{i:03d}", "SNAPSHOT_DATE": date(2026,1,1)}
        if split:
            row["SPLIT"] = "TRAIN" if i < 6 else "TEST"
        for j, col in enumerate(NUMERIC_FEATURES):
            row[col] = float(i+j+1)
        for col in CATEGORICAL_FEATURES:
            row[col] = "A" if i % 2 == 0 else "B"
        if include_target:
            row[TARGET_COL] = float((i+1)*100)
        result.append(row)
    return result


@pytest.fixture
def inputs(spark):
    training=spark.createDataFrame(rows(), schema(include_target=True))
    score_rows=rows(include_target=False, split=False)[-2:]
    scoring=spark.createDataFrame(score_rows, schema(include_target=False, include_split=False))
    return training, scoring


def test_constructor_requires_positive_limits():
    with pytest.raises(ValueError, match="max_train_rows"):
        CustomerSpendModel(max_train_rows=0)
    with pytest.raises(ValueError, match="inference_batch_size"):
        CustomerSpendModel(inference_batch_size=0)


def test_validate_columns_accepts_valid_inputs(inputs):
    training, scoring=inputs
    CustomerSpendModel().validate_columns(training, scoring)


def test_validate_columns_rejects_target_in_scoring(inputs):
    training, scoring=inputs
    scoring_with_target=scoring.withColumn(TARGET_COL, scoring["SPEND_90D"])
    with pytest.raises(ValueError, match="must not contain the target"):
        CustomerSpendModel().validate_columns(training, scoring_with_target)


def test_collect_splits_includes_ids_for_hash_and_caps_sample(inputs):
    training, _=inputs
    result=CustomerSpendModel(max_train_rows=4).collect_splits(training)
    train_pd, test_spark, train_count, test_count, sample_count=result
    assert (train_count, test_count, sample_count)==(6, 2, 4)
    assert len(train_pd)==4
    assert list(train_pd.columns)==MODEL_FEATURES+[TARGET_COL]
    assert set(IDENTIFIER_COLUMNS).issubset(test_spark.columns)
    assert test_spark.count()==2


def test_collect_splits_sample_is_repeatable(inputs):
    training, _=inputs
    model=CustomerSpendModel(max_train_rows=4)
    first=model.collect_splits(training)[0]
    second=model.collect_splits(training)[0]
    cols=MODEL_FEATURES+[TARGET_COL]
    pd.testing.assert_frame_equal(
        first[cols].sort_values(cols).reset_index(drop=True),
        second[cols].sort_values(cols).reset_index(drop=True),
    )


def test_collect_splits_rejects_empty_split(spark):
    training=spark.createDataFrame(rows(), schema(include_target=True))
    only_train=training.withColumn("SPLIT", __import__("pyspark.sql.functions", fromlist=["lit"]).lit("TRAIN"))
    with pytest.raises(ValueError, match="TRAIN and TEST must be non-empty"):
        CustomerSpendModel(max_train_rows=4).collect_splits(only_train)


def test_build_pipeline_has_expected_model_configuration():
    pipeline=CustomerSpendModel().build_pipeline()
    assert pipeline.named_steps["regressor"].n_estimators==300
    assert pipeline.named_steps["regressor"].random_state==42


def test_train_and_evaluate_fits_pipeline():
    model=CustomerSpendModel()
    train_pd=pd.DataFrame(rows()[:6])
    model.train_and_evaluate(train_pd)
    predictions=model.pipeline.predict(train_pd[MODEL_FEATURES])
    assert len(predictions)==6
    assert np.isfinite(predictions).all()


def test_calculate_metrics_values_and_nonnegative_predictions():
    metrics=CustomerSpendModel.calculate_metrics(
        [100.0, 200.0, 300.0], [110.0, 190.0, 310.0]
    )
    assert metrics["MAE"]==pytest.approx(10.0)
    assert metrics["RMSE"]==pytest.approx(10.0)
    assert metrics["WAPE"]==pytest.approx(0.05)
    assert metrics["R2"]==pytest.approx(0.985)
    clipped=CustomerSpendModel.calculate_metrics([100.0,200.0],[-10.0,200.0])
    assert clipped["MAE"]==pytest.approx(50.0)


def test_calculate_metrics_rejects_mismatched_or_empty_arrays():
    with pytest.raises(ValueError, match="equal shapes"):
        CustomerSpendModel.calculate_metrics([1.0,2.0],[1.0])
    with pytest.raises(ValueError, match="empty arrays"):
        CustomerSpendModel.calculate_metrics([],[])
