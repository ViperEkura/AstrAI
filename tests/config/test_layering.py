"""Guard that astrai/config/ has no static imports from upper layers."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from astrai.config import STRATEGY_CAPABILITIES, StrategyCapabilities
from astrai.config.inference_config import (
    InferenceConfig,
    resolve_generation_parameters,
)
from astrai.trainer.strategy import BaseStrategy, StrategyFactory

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


def test_strategy_capabilities_are_immutable_and_root_imports_are_torch_free():
    with pytest.raises(TypeError):
        STRATEGY_CAPABILITIES["custom"] = StrategyCapabilities()  # type: ignore[index]

    probe = (
        "import sys, astrai, astrai.envs, astrai.logging; "
        "from astrai.config import ComponentSpec, TrainConfig; "
        "TrainConfig("
        "model=ComponentSpec(type='autoregressive_lm'), "
        "dataset=ComponentSpec(type='online_grpo'), "
        "optimizer=ComponentSpec(type='adamw'), "
        "scheduler=ComponentSpec(type='cosine'), "
        "strategy='online_grpo', strategy_kwargs={'group_size': 2}); "
        "assert 'torch' not in sys.modules; "
        "assert 'astrai.trainer' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_strategy_factory_rejects_conflicting_builtin_capabilities():
    class _Dummy(BaseStrategy):
        def compute_loss(self, batch):
            raise NotImplementedError

    with pytest.raises(ValueError, match="capabilities conflict"):
        StrategyFactory.register("dpo", capabilities=StrategyCapabilities(online=True))(
            _Dummy
        )


def test_inference_config_dataclass_and_non_negative_max_tokens():
    cfg = InferenceConfig(max_splits=64, max_num_batched_tokens=2048)
    assert cfg.max_splits == 64
    assert cfg.max_num_batched_tokens == 2048
    assert cfg.default_rep_window == 64

    resolved = resolve_generation_parameters(
        {"max_new_tokens": 32}, {}, prompt_length=200, max_seq_len=128
    )
    assert resolved["max_tokens"] == 0
