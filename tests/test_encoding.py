"""Regression guard: every text read/write states its encoding (Windows defaults to cp1252, which garbled
'—' and '·' in the demo's archived reports). Uses the AST, so calls that span several lines are judged whole."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _is_binary_mode(call: ast.Call) -> bool:
    mode = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "mode"), None)
    return isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value


def test_no_text_io_without_encoding():
    bad = []
    for f in list((ROOT / "src").rglob("*.py")) + list((ROOT / "app").rglob("*.py")):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or any(k.arg == "encoding" for k in node.keywords):
                continue
            fn = node.func
            text_path_io = isinstance(fn, ast.Attribute) and fn.attr in ("read_text", "write_text")
            builtin_open = isinstance(fn, ast.Name) and fn.id == "open" and not _is_binary_mode(node)
            if text_path_io or builtin_open:
                bad.append(f"{f.relative_to(ROOT)}:{node.lineno}")
    assert not bad, "text I/O without explicit encoding: " + ", ".join(bad)
