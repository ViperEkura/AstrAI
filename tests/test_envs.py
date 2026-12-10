"""Tests for centralized astrai.envs registry."""

import pytest

from astrai import envs


def test_lazy_bool_and_validation(monkeypatch):
    monkeypatch.delenv("ASTRAI_BATCH_INVARIANT", raising=False)
    assert envs.ASTRAI_BATCH_INVARIANT is False

    monkeypatch.setenv("ASTRAI_BATCH_INVARIANT", "true")
    assert envs.ASTRAI_BATCH_INVARIANT is True

    monkeypatch.setenv("ASTRAI_BATCH_INVARIANT", "0")
    assert envs.ASTRAI_BATCH_INVARIANT is False

    monkeypatch.setenv("ASTRAI_BATCH_INVARIANT", "maybe")
    with pytest.raises(ValueError, match="ASTRAI_BATCH_INVARIANT"):
        _ = envs.ASTRAI_BATCH_INVARIANT


def test_canonical_overrides_legacy_and_active_vars(monkeypatch):
    for name in (
        "ASTRAI_LOG_LEVEL",
        "ASTR_LOG_LEVEL",
        "ASTRAI_OPS",
        "ASTR_OPS",
        "ASTRAI_GEMM_TUNE_TRIGGER",
        "ASTR_GEMM_TUNE_TRIGGER",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("ASTR_LOG_LEVEL", "debug")
    monkeypatch.setenv("ASTR_GEMM_TUNE_TRIGGER", "7")
    assert envs.ASTRAI_LOG_LEVEL == "DEBUG"
    assert envs.ASTRAI_GEMM_TUNE_TRIGGER == 7
    active = envs.active_env_vars()
    assert active["ASTRAI_LOG_LEVEL"] == "DEBUG"
    assert active["ASTRAI_GEMM_TUNE_TRIGGER"] == 7

    monkeypatch.setenv("ASTRAI_LOG_LEVEL", "warning")
    assert envs.ASTRAI_LOG_LEVEL == "WARNING"


def test_batch_invariant_seeds_attention_selection(monkeypatch):
    from astrai.extension import runtime as op_ctx

    monkeypatch.delenv("ASTRAI_OPS", raising=False)
    monkeypatch.delenv("ASTR_OPS", raising=False)
    monkeypatch.setenv("ASTRAI_BATCH_INVARIANT", "1")
    saved = op_ctx.get_process_choices()
    op_ctx.reset_process_choices(None)
    try:
        assert (
            op_ctx.snapshot_op_selection().choice("attention")[0] == "cuda_consistent"
        )
    finally:
        op_ctx.reset_process_choices(saved)
