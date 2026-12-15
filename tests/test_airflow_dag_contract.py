"""Static DAG contract tests; importing Airflow or running tasks is unnecessary."""
import ast
from pathlib import Path

import ast
from pathlib import Path

DAG_FILE = (
    Path(__file__).resolve().parents[1]
    / "dags"
    / "customer_90d_spend_forecast.py"
)


def load_dag_ast():
    """Load the Airflow DAG source as an AST without importing Airflow."""
    source = DAG_FILE.read_text(encoding="utf-8")
    return ast.parse(source, filename=str(DAG_FILE))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DAG_FILE = PROJECT_ROOT / "dags" / "customer_90d_spend_forecast.py"



def test_dag_declares_expected_id_and_daily_schedule():
    tree = load_dag_ast()

    dag_calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "DAG"
    ]

    assert len(dag_calls) == 1

    kwargs = {
        kw.arg: kw.value
        for kw in dag_calls[0].keywords
    }

    # Verify DAG ID
    assert (
        ast.literal_eval(kwargs["dag_id"])
        == "customer_90d_spend_forecast"
    )

    # Verify daily 7 AM IST cron schedule
    assert (
        ast.literal_eval(kwargs["schedule"])
        == "0 7 * * *"
    )

    # Verify catchup is disabled
    assert (
        ast.literal_eval(kwargs["catchup"])
        is False
    )

    # Verify only one active DAG run
    assert (
        ast.literal_eval(kwargs["max_active_runs"])
        == 1
    )

    # Verify timezone-aware start date
    start_date = kwargs["start_date"]

    assert isinstance(start_date, ast.Call)
    assert isinstance(start_date.func, ast.Attribute)
    assert start_date.func.attr == "datetime"

    start_kwargs = {
        kw.arg: kw.value
        for kw in start_date.keywords
    }

    assert (
        ast.literal_eval(start_kwargs["tz"])
        == "Asia/Kolkata"
    )



def test_dag_contains_exact_six_expected_task_ids():
    expected = {
        "generate_synthetic_data", "ingest_data_to_snowflake", "extract_data_from_snowflake",
        "build_features_and_targets", "train_and_evaluate_model", "independent_batch_scoring",
    }
    found = {ast.literal_eval(kw.value) for n in ast.walk(load_dag_ast())
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "PythonOperator"
             for kw in n.keywords if kw.arg == "task_id"}
    assert found == expected


def test_dag_defines_six_task_callables():
    tree = load_dag_ast()
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"generate_data", "ingest_to_snowflake", "extract_from_snowflake", "engineer_features",
            "train_model", "run_batch_scoring"}.issubset(names)


def test_dag_has_run_isolated_s3_prefix_sanitization():
    fn = next(n for n in load_dag_ast().body if isinstance(n, ast.FunctionDef) and n.name == "s3_run_prefix")
    source = ast.unparse(fn)
    assert "dag_run.run_id" in source
    assert "safe_run_id" in source
    assert "customer_90d_spend_forecast" in source


def test_dag_uses_sequential_task_dependency_chain():
    tree = load_dag_ast()
    source = ast.unparse(tree)
    chain = "task_generate >> task_ingest >> task_extract >> task_features >> task_train >> task_score"
    assert chain in source


def test_batch_scoring_uses_saved_model_and_scoring_features_without_snowflake_query():
    tree = load_dag_ast()
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "run_batch_scoring"
    )
    source = ast.unparse(fn)

    assert "download_directory" in source
    assert "scoring_features" in source
    assert "download_file" in source
    assert "customer_90d_spend_model.joblib" in source

    # Airflow delegates inference to the reusable shell script.
    assert "score.sh" in source
    assert "subprocess.run" in source
    assert "check=True" in source

    # Output is uploaded to the run-specific S3 location.
    assert "upload_directory" in source
    assert "batch_scoring" in source

    # No direct scoring implementation inside the DAG.
    assert "_score_customers" not in source
    assert "_save_forecast" not in source
