"""Static contract tests for main.py; do not execute external services."""
import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_FILE = PROJECT_ROOT / "main.py"


def load_main_ast():
    return ast.parse(MAIN_FILE.read_text(encoding="utf-8"))


def find_function(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def test_main_defines_expected_pipeline_entrypoint():
    tree = load_main_ast()
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"load_data", "main"}.issubset(names)


def test_main_uses_expected_scoring_snapshot():
    tree = load_main_ast()
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)]
    values = {t.id: n.value for n in assignments for t in n.targets if isinstance(t, ast.Name)}
    assert ast.literal_eval(values["SCORING_SNAPSHOT_DATE"]) == "2026-12-01"


def test_main_pipeline_calls_stages_in_expected_order():
    fn = find_function(load_main_ast(), "main")
    source = ast.unparse(fn)
    expected = ["load_data(", "DataGenerator(", "generate_and_save(", "DataIngestion(", "DataExtraction(",
                "FeatureEngineer(", "run_modelling(", "CustomerSpendScorer("]
    positions = [source.index(name) for name in expected]
    assert positions == sorted(positions)


def test_main_returns_all_pipeline_outputs():
    fn = find_function(load_main_ast(), "main")
    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    assert len(returns) == 1
    assert isinstance(returns[0].value, ast.Tuple)
    assert len(returns[0].value.elts) == 9


def test_main_uses_saved_data_only_when_both_files_exist():
    fn = find_function(load_main_ast(), "main")
    tests = [n for n in ast.walk(fn) if isinstance(n, ast.If)]
    assert any("CUSTOMER_FILE" in ast.unparse(n.test) and "TRANSACTION_FILE" in ast.unparse(n.test)
               for n in tests)
