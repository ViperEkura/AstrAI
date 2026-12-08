"""Guard that astrai/config/ has no static imports from upper layers."""

import ast
from pathlib import Path

FORBIDDEN_PREFIXES = (
    "astrai.model",
    "astrai.trainer",
    "astrai.inference",
    "astrai.extension",
)


def test_config_package_has_no_upper_layer_imports():
    config_dir = Path(__file__).resolve().parents[2] / "astrai" / "config"
    violations = []
    for py_file in sorted(config_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(FORBIDDEN_PREFIXES):
                        violations.append(f"{py_file.name}:{node.lineno}: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(FORBIDDEN_PREFIXES):
                    violations.append(f"{py_file.name}:{node.lineno}: {node.module}")
    assert not violations, f"astrai/config imports upper layers: {violations}"
