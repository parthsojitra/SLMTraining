"""Unit tests for centralized settings and YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from slm_sms.core.config import load_yaml_config, settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_load_generation_yaml_config():
    cfg = load_yaml_config(PROJECT_ROOT / "config" / "generation_config.yaml")
    assert cfg["dataset"]["samples"] == 2500
    assert cfg["dataset"]["seed"] == 42


def test_load_train_yaml_config():
    cfg = load_yaml_config(PROJECT_ROOT / "config" / "train_config.yaml")
    assert cfg["model"]["model_id"] == "Qwen/Qwen3.5-2B"
    assert cfg["model"]["tuning_mode"] == "lora"
    assert cfg["qlora"]["bits"] == 4
    assert cfg["qlora"]["quant_type"] == "nf4"
    assert cfg["qlora"]["double_quant"] is True
    assert cfg["lora"]["r"] == 16
    assert cfg["training"]["num_train_epochs"] >= 1
    assert cfg["training"]["gradient_checkpointing"] is True


def test_load_yaml_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_yaml_config(tmp_path / "does_not_exist.yaml")


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SLM_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
    monkeypatch.setenv("SLM_MAX_NEW_TOKENS", "96")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "slm-custom")
    assert settings.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert settings.max_new_tokens == 96
    assert settings.otel_service_name == "slm-custom"


def test_settings_lora_and_qlora_env_modes(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "SLM_TUNING_MODE",
        "SLM_USE_4BIT",
        "SLM_USE_8BIT",
        "SLM_QLORA_BITS",
        "SLM_QLORA_QUANT_TYPE",
        "SLM_QLORA_DOUBLE_QUANT",
        "SLM_QLORA_COMPUTE_DTYPE",
    ):
        monkeypatch.delenv(var, raising=False)

    assert settings.tuning_mode == "lora"
    assert settings.use_4bit is False
    assert settings.use_8bit is False
    assert settings.qlora_bits == 4
    assert settings.qlora_quant_type == "nf4"
    assert settings.qlora_double_quant is True
    assert settings.qlora_compute_dtype == "auto"

    monkeypatch.setenv("SLM_TUNING_MODE", "qlora")
    assert settings.tuning_mode == "qlora"
    assert settings.use_4bit is True
    assert settings.use_8bit is False

    monkeypatch.setenv("SLM_QLORA_BITS", "8")
    monkeypatch.setenv("SLM_QLORA_QUANT_TYPE", "fp4")
    monkeypatch.setenv("SLM_QLORA_DOUBLE_QUANT", "false")
    monkeypatch.setenv("SLM_QLORA_COMPUTE_DTYPE", "float16")
    assert settings.use_4bit is False
    assert settings.use_8bit is True
    assert settings.qlora_quant_type == "fp4"
    assert settings.qlora_double_quant is False
    assert settings.qlora_compute_dtype == "float16"

    monkeypatch.delenv("SLM_TUNING_MODE", raising=False)
    monkeypatch.delenv("SLM_QLORA_BITS", raising=False)
    monkeypatch.setenv("SLM_USE_4BIT", "true")
    assert settings.tuning_mode == "qlora"
    assert settings.use_4bit is True

    monkeypatch.setenv("SLM_TUNING_MODE", "lora")
    with pytest.raises(ValueError, match="Conflicting settings"):
        _ = settings.tuning_mode

    monkeypatch.setenv("SLM_TUNING_MODE", "invalid")
    with pytest.raises(ValueError, match="Invalid SLM_TUNING_MODE"):
        _ = settings.tuning_mode
