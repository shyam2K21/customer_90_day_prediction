"""Static DAG contract tests; Airflow does not need to be imported."""
import ast
from pathlib import Path

DAG_FILE = Path(__file__).resolve().parents[1] / "dags" / "customer_90d_spend_forecast.py"


def load_dag_ast():
    return ast.parse(DAG_FILE.read_text(encoding="utf-8"), filename=str(DAG_FILE))


def test_dag_configuration():
    tree = load_dag_ast()
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "DAG"]
    assert len(calls) == 1
    kwargs = {kw.arg: kw.value for kw in calls[0].keywords}
    assert ast.literal_eval(kwargs["dag_id"]) == "customer_90d_spend_forecast"
    assert ast.literal_eval(kwargs["schedule"]) == "0 7 * * *"
    assert ast.literal_eval(kwargs["catchup"]) is False
    assert ast.literal_eval(kwargs["max_active_runs"]) == 1
    start = kwargs["start_date"]
    assert isinstance(start, ast.Call) and start.func.attr == "datetime"
    start_kwargs = {kw.arg: kw.value for kw in start.keywords}
    assert ast.literal_eval(start_kwargs["tz"]) == "Asia/Kolkata"


def test_dag_declares_expected_tasks():
    expected = {
        "check_snowflake_row_counts", "generate_synthetic_data",
        "ingest_data_to_snowflake", "continue_to_extraction",
        "extract_data_from_snowflake", "build_features_and_targets",
        "train_and_evaluate_model", "independent_batch_scoring",
    }
    found = set()
    for node in ast.walk(load_dag_ast()):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"PythonOperator", "BranchPythonOperator", "EmptyOperator"}:
                for kw in node.keywords:
                    if kw.arg == "task_id":
                        found.add(ast.literal_eval(kw.value))
    assert found == expected


def test_count_check_uses_generator_defaults_and_ingestion_connection():
    tree = load_dag_ast()
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "check_snowflake_data")
    source = ast.unparse(fn)
    for expected in (
        "DataGenerator", "generator.n_customers", "generator.n_transactions",
        "DataIngestion", "ingestion.connect()", "ingestion.close()",
        "INFORMATION_SCHEMA.TABLES", "ingestion.customer_table",
        "ingestion.transaction_table",
    ):
        assert expected in source


def test_count_check_selects_correct_branch():
    tree = load_dag_ast()
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "check_snowflake_data")
    source = ast.unparse(fn)
    assert "continue_to_extraction" in source
    assert "generate_synthetic_data" in source
    assert "customer_count == expected_customers" in source
    assert "transaction_count == expected_transactions" in source


def test_branch_and_join_dependencies_are_declared():
    source = ast.unparse(load_dag_ast())
    assert "BranchPythonOperator" in source
    assert "TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS" in source
    assert "task_check >> [task_generate, task_continue]" in source
    assert "task_generate >> task_ingest >> task_continue" in source
    assert "task_continue >> task_extract >> task_features >> task_train >> task_score" in source


def test_s3_run_prefix_is_isolated_by_dag_run():
    tree = load_dag_ast()
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "s3_run_prefix")
    source = ast.unparse(fn)
    assert "dag_run.run_id" in source
    assert "safe_run_id" in source
    assert "customer_90d_spend_forecast" in source


def test_batch_scoring_uses_saved_model_and_score_script():
    tree = load_dag_ast()
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "run_batch_scoring")
    source = ast.unparse(fn)
    for expected in (
        "download_directory", "scoring_features", "download_file",
        "customer_90d_spend_model.joblib", "score.sh", "subprocess.run",
        "check=True", "upload_directory", "batch_scoring",
    ):
        assert expected in source
    assert "_score_customers" not in source
    assert "_save_forecast" not in source
