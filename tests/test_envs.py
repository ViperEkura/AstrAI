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
