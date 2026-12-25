"""资源路径解析与自检。

处理：
- 源码运行 vs PyInstaller 打包后的路径差异
- 模型文件、规则文件、证据目录的存在性与完整性
- 缺失资源的诊断与提示
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple


class ResourceError(Exception):
    """资源缺失或损坏。"""


class ResourcePaths(NamedTuple):
    """资源路径集合。"""
    root: Path          # 项目根目录
    resources: Path     # resources/
    models: Path        # resources/models/
    data: Path          # data/
    logs: Path          # data/logs/
    evidence: Path      # data/evidence/


def get_resource_paths(data_dir: str | Path | None = None) -> ResourcePaths:
    """获取资源路径（自动处理源码运行与打包运行）。

    与 ``config.resolve_path`` 保持同一规则：相对路径一律相对 ``zhunxun/`` 包目录。

    Args:
        data_dir: 可选的数据目录覆盖值（从 config.json 读取）
    """
    from .config import DATA_ROOT, PACKAGE_ROOT, resolve_path

    resources = PACKAGE_ROOT / "resources"
    data = resolve_path(data_dir or "data", DATA_ROOT)

    return ResourcePaths(
        root=PACKAGE_ROOT,
        resources=resources,
        models=resources / "models",
        data=data,
        logs=data / "logs",
        evidence=data / "evidence",
    )


def check_model(model_path: Path) -> dict[str, str | int]:
    """检查模型文件存在性与基本信息。"""
    if not model_path.exists():
        raise ResourceError(f"模型文件不存在: {model_path}")
    
    size_mb = model_path.stat().st_size / (1024 * 1024)
    if size_mb < 1:
        raise ResourceError(f"模型文件过小（{size_mb:.2f} MB），可能损坏")
    
    # 计算 SHA256（可选，用于校验完整性）
    sha256 = hashlib.sha256()
    with open(model_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    
    return {
        "path": str(model_path),
        "size_mb": f"{size_mb:.2f}",
        "sha256": sha256.hexdigest()[:16] + "...",
    }


def check_rules(rules_path: Path) -> list[dict[str, str | bool]]:
    """检查规则文件格式。"""
    if not rules_path.exists():
        raise ResourceError(f"规则文件不存在: {rules_path}")
    
    try:
        with open(rules_path, encoding="utf-8-sig") as f:
            rules = json.load(f)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResourceError(f"规则文件格式错误: {exc}") from exc
    
    if not isinstance(rules, list):
        raise ResourceError("规则文件应为 JSON 数组")
    
    required_fields = {"name", "event_type", "classes", "polygon", "dwell_s", "conf_thr", "cooldown_s", "severity"}
    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise ResourceError(f"规则 [{idx}] 必须是 JSON 对象")
        missing = required_fields - set(rule.keys())
        if missing:
            raise ResourceError(f"规则 [{idx}] 缺少字段: {sorted(missing)}")

    from .ai_core.rule_engine import RuleError, parse_rules
    try:
        validated = parse_rules(rules)
    except RuleError as exc:
        raise ResourceError(f"规则文件 {rules_path.name} 不可用：{exc}") from exc
    return [{"name": r.name, "type": r.event_type, "enabled": r.enabled} for r in validated]


def check_config(config_path: Path) -> dict[str, str]:
    """检查配置文件格式。"""
    if not config_path.exists():
        raise ResourceError(f"配置文件不存在: {config_path}")
    
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as exc:
        raise ResourceError(f"配置文件格式错误: {exc}") from exc
    
    if not isinstance(cfg, dict):
        raise ResourceError("配置文件应为 JSON 对象")
    
    # 检查必需的顶层键
    required_sections = {"app", "model", "sampler"}
    missing = required_sections - set(cfg.keys())
    if missing:
        raise ResourceError(f"配置文件缺少节: {sorted(missing)}")
    
    return {
        "data_dir": cfg.get("app", {}).get("data_dir", "data"),
        "log_level": cfg.get("app", {}).get("log_level", "INFO"),
        "model_path": cfg.get("model", {}).get("path", "resources/models/yolov8n.onnx"),
    }


def ensure_data_dirs(paths: ResourcePaths) -> None:
    """确保数据目录存在（logs, evidence 等）。"""
    paths.data.mkdir(parents=True, exist_ok=True)
    paths.logs.mkdir(parents=True, exist_ok=True)
    paths.evidence.mkdir(parents=True, exist_ok=True)


def run_self_check(data_dir: str | Path | None = None, *, config: dict | None = None) -> dict:
    """按实际生效的配置自检；模型或规则缺失时仍报告资源错误。"""
    from .config import load_config

    # GUI 已经完成深合并及损坏回退，不能重新读取损坏的原始文件。
    cfg = load_config() if config is None else config
    paths = get_resource_paths(data_dir if data_dir is not None else cfg["app"]["data_dir"])
    config_info = {"data_dir": str(paths.data), "log_level": cfg["app"]["log_level"],
                   "model_path": cfg["model"]["path"]}

    # 检查模型（路径规则与 config.model_path 一致）
    from .config import resolve_path
    model_path = resolve_path(config_info["model_path"], paths.root)
    model_info = check_model(model_path)
    
    # 检查规则
    rules_path = paths.resources / "rules.json"
    rules_info = check_rules(rules_path)
    
    # 确保数据目录
    ensure_data_dirs(paths)
    
    return {
        "status": "ok",
        "root": str(paths.root),
        "config": config_info,
        "model": model_info,
        "rules": [r["name"] for r in rules_info],
        "rules_count": len(rules_info),
    }
