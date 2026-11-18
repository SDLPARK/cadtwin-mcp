"""The MCP code (src/cadtwin) never depends on the evaluation (eval/cadtwin_eval)."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "cadtwin"


def test_mcp_code_does_not_import_the_evaluation():
    found = [str(path.relative_to(SRC)) for path in SRC.rglob("*") if path.is_file()
             and path.suffix in (".py", ".js", ".json") and "cadtwin_eval" in path.read_text("utf-8")]
    assert found == []
