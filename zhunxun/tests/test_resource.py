"""测试 resource.py 资源自检功能。"""

from __future__ import annotations

import pytest

from zhunxun.resource import (
    ResourceError,
    check_config,
    check_model,
    check_rules,
    get_resource_paths,
)


def test_get_resource_paths():
    """测试路径解析。"""
    paths = get_resource_paths()
    assert paths.root.exists()
    assert paths.resources.exists()
    assert paths.models.exists()


def test_check_model_exists():
    """测试模型文件检查。"""
    paths = get_resource_paths()
    model_path = paths.models / "yolov8n.onnx"
    
    if model_path.exists():
        result = check_model(model_path)
        assert "path" in result
        assert "size_mb" in result
        assert "sha256" in result
    else:
        pytest.skip("模型文件不存在，跳过测试")


def test_check_model_missing(tmp_path):
    """测试模型文件缺失。"""
    with pytest.raises(ResourceError, match="模型文件不存在"):
        check_model(tmp_path / "missing.onnx")


def test_check_rules_valid():
    """测试有效规则文件。"""
    paths = get_resource_paths()
    rules_path = paths.resources / "rules.json"
    
    if rules_path.exists():
        result = check_rules(rules_path)
        assert isinstance(result, list)
        assert all("name" in r for r in result)
    else:
        pytest.skip("规则文件不存在，跳过测试")


def test_check_rules_invalid_format(tmp_path):
    """测试无效规则格式。"""
    invalid_rules = tmp_path / "invalid.json"
    invalid_rules.write_text('{"not": "array"}', encoding="utf-8")
    
    with pytest.raises(ResourceError, match="规则文件应为 JSON 数组"):
        check_rules(invalid_rules)


def test_check_rules_missing_fields(tmp_path):
    """测试缺少字段的规则。"""
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text('[{"name": "test"}]', encoding="utf-8")
    
    with pytest.raises(ResourceError, match="缺少字段"):
        check_rules(incomplete)


def test_check_config_valid():
    """测试有效配置文件。"""
    paths = get_resource_paths()
    config_path = paths.resources / "config.json"
    
    if config_path.exists():
        result = check_config(config_path)
        assert "data_dir" in result
        assert "log_level" in result
        assert "model_path" in result
    else:
        pytest.skip("配置文件不存在，跳过测试")


def test_check_config_missing_section(tmp_path):
    """测试缺少节的配置。"""
    incomplete_cfg = tmp_path / "config.json"
    incomplete_cfg.write_text('{"app": {}}', encoding="utf-8")
    
    with pytest.raises(ResourceError, match="配置文件缺少节"):
        check_config(incomplete_cfg)


def test_self_check_uses_effective_config(tmp_path, monkeypatch):
    """部分配置和损坏回退均应使用同一份配置，不能再被二次读取拦截。"""
    from zhunxun import config, resource

    path = tmp_path / "config.json"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", path)
    path.write_text('{"model":{"threads":2}}', encoding="utf-8-sig")
    cfg = config.load_config()
    assert cfg["model"]["threads"] == 2
    path.write_bytes(bytes([255, 0]))
    assert resource.run_self_check(tmp_path, config=cfg)["status"] == "ok"
    fallback = config.load_config()
    assert "_load_error" in fallback
    assert resource.run_self_check(tmp_path, config=fallback)["status"] == "ok"
    fallback["model"]["path"] = str(tmp_path / "gone.onnx")
    with pytest.raises(ResourceError, match="模型文件不存在"):
        resource.run_self_check(tmp_path, config=fallback)


def test_semantic_rule_check(tmp_path):
    """Windows 带 BOM 文件能加载；坏区域或非对象条目应当提供明确错误。"""
    import json
    from zhunxun.ai_core.rule_engine import load_rules

    path = tmp_path / "rules.json"
    raw = json.loads((get_resource_paths().resources / "rules.json").read_text(encoding="utf-8"))
    path.write_text(json.dumps(raw), encoding="utf-8-sig")
    assert len(check_rules(path)) == len(load_rules(path)) == 2
    raw[0]["polygon"] = [[0.1, 0.2]]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ResourceError, match="polygon"):
        check_rules(path)
    path.write_text("[null]", encoding="utf-8")
    with pytest.raises(ResourceError, match="对象"):
        check_rules(path)
