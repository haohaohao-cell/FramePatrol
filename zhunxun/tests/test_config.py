import json

import pytest

from zhunxun.config import (
    DEFAULTS,
    ConfigError,
    load_config,
    save_config,
    validate_config,
)


def test_defaults_load_when_missing(tmp_path):
    config = load_config(tmp_path / "missing.json")
    assert config["app"]["data_dir"] == "data"
    assert config["model"]["input_size"] == 640


def test_deep_merge_keeps_unspecified_fields(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model": {"threads": 4}}), encoding="utf-8")
    config = load_config(path)
    assert config["model"]["threads"] == 4
    assert config["model"]["input_size"] == 640
    assert config["sampler"]["fps_min"] == 1


def test_invalid_fps_order_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"sampler": {"fps_min": 8, "fps_max": 2}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="fps_min"):
        load_config(path)


def test_corrupt_json_falls_back(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not-json", encoding="utf-8")
    config = load_config(path)
    assert config["app"]["theme"] == DEFAULTS["app"]["theme"]
    assert "_load_error" in config


def test_corrupt_json_can_raise(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path, fallback_on_error=False)


def test_save_roundtrip_and_validation(tmp_path):
    config = load_config(tmp_path / "missing.json")
    config["model"]["threads"] = 6
    target = tmp_path / "out" / "config.json"
    save_config(config, target)
    loaded = load_config(target)
    assert loaded["model"]["threads"] == 6
    assert validate_config(loaded) == []


def test_validate_rejects_bad_input_size():
    config = load_config()
    config["model"]["input_size"] = 650
    errors = validate_config(config)
    assert any("input_size" in error for error in errors)


def test_invalid_recheck_and_model_path_rejected(tmp_path):
    """启动前拦截无效的模型路径和复核参数，避免分析时才失败。"""
    cfg = load_config(tmp_path / "missing.json")
    cfg["model"]["path"] = " "
    cfg["recheck"].update(conf_low=0.45, conf_high=0.45, expand=0.8)
    errors = "; ".join(validate_config(cfg))
    assert all(key in errors for key in ("model.path", "conf_low", "recheck.expand"))
