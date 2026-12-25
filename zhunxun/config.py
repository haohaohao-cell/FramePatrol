"""config.json 的读取、默认值合并、校验与原子写。

设计要点
--------
1. 默认值集中在 ``DEFAULTS``，用户配置只需写想改的字段。
2. 所有相对路径都相对 ``zhunxun/`` 包目录解析，不受启动时工作目录影响。
3. 配置损坏时 ``load_config`` 可以选择回退默认值，保证程序能启动。
4. 写出采用「临时文件 + os.replace」，避免写一半断电留下半个 JSON。
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else PACKAGE_ROOT
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "resources" / "config.json"

DEFAULTS: dict[str, Any] = {
    "app": {
        "data_dir": "data",
        "theme": "light",
        "log_level": "INFO",
    },
    "model": {
        "path": "resources/models/yolov8n.onnx",
        "input_size": 640,
        "providers": ["CPUExecutionProvider"],
        "threads": 6,
        "conf_thr": 0.25,
        "iou_thr": 0.45,
    },
    "sampler": {
        "fps_min": 1.0,
        "fps_max": 10.0,
        "diff_thr": 0.02,
        "blur_thr": 30.0,
        "info_floor": 0.10,
    },
    "recheck": {
        "conf_low": 0.25,
        "conf_high": 0.45,
        "expand": 1.6,
        "enable": True,
    },
    # 不比对空场时，把含“行李箱”的规则区域切块再检测，找小箱子；很慢，默认关。
    "occupancy": {
        "tile_scan": False,
    },
    # 登录页是否允许自助注册（只能注册值班员）。
    "auth": {
        "allow_register": True,
    },
    "export": {
        "out_dir": "data/exports",
        "report_title": "巡检报告",
    },
    "network": {
        "enable": False,
    },
}


class ConfigError(ValueError):
    """配置字段缺失、类型错误或越界。"""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并，``override`` 中的标量覆盖 ``base``，字典逐层合并。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_path(value: str | os.PathLike[str], base: Path | None = None) -> Path:
    """把配置里的相对路径解析成绝对路径。"""
    path = Path(value)
    if path.is_absolute():
        return path
    return ((base or PACKAGE_ROOT) / path).resolve()


def data_dir(config: dict[str, Any]) -> Path:
    """返回并创建运行期数据目录。"""
    path = resolve_path(config["app"]["data_dir"], DATA_ROOT)
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_path(config: dict[str, Any]) -> Path:
    """返回配置中模型文件的绝对路径（相对路径按程序目录解析）。"""
    return resolve_path(config["model"]["path"])


def log_level(config: dict[str, Any]) -> str:
    """返回日志级别（大写），未配置时为 INFO。"""
    return str(config["app"].get("log_level", "INFO")).upper()


def load_config(
    path: str | os.PathLike[str] | None = None,
    *,
    fallback_on_error: bool = True,
) -> dict[str, Any]:
    """读取并校验配置。

    Parameters
    ----------
    path:
        配置文件路径；默认 ``resources/config.json``。
    fallback_on_error:
        文件损坏/JSON 非法时是否回退到默认配置。字段类型错误仍会抛
        :class:`ConfigError`，避免把明显写错的配置带进运行期。
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    config = copy.deepcopy(DEFAULTS)

    if not cfg_path.exists():
        return config

    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ConfigError("config.json 顶层必须是对象")
        config = deep_merge(DEFAULTS, raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ConfigError) as exc:
        if not fallback_on_error:
            raise ConfigError(f"配置文件无法读取：{cfg_path}：{exc}") from exc
        # 回退默认值；调用方可通过日志看到本条 message。
        config = copy.deepcopy(DEFAULTS)
        config["_load_error"] = str(exc)

    errors = validate_config(config)
    if errors:
        raise ConfigError("；".join(errors))
    return config


def validate_config(config: dict[str, Any]) -> list[str]:
    """返回错误列表，空列表代表通过。"""
    errors: list[str] = []

    def need(section: str, key: str, types: tuple[type, ...]) -> Any:
        section_obj = config.get(section)
        if not isinstance(section_obj, dict):
            errors.append(f"{section} 必须是对象")
            return None
        value = section_obj.get(key)
        if not isinstance(value, types) or (isinstance(value, bool) and bool not in types):
            errors.append(f"{section}.{key} 类型应为 {types}，实际为 {type(value).__name__}")
            return None
        return value

    model_file = need("model", "path", (str,))
    if model_file is not None and not model_file.strip():
        errors.append("model.path 不能为空")

    threads = need("model", "threads", (int,))
    if threads is not None and not 1 <= threads <= 128:
        errors.append("model.threads 必须在 1~128 之间")

    input_size = need("model", "input_size", (int,))
    if input_size is not None and (input_size % 32 != 0 or not 320 <= input_size <= 1280):
        errors.append("model.input_size 必须是 32 的倍数且在 320~1280 之间")

    conf_thr = need("model", "conf_thr", (int, float))
    if conf_thr is not None and not 0.0 < float(conf_thr) < 1.0:
        errors.append("model.conf_thr 必须在 (0, 1) 内")

    iou_thr = need("model", "iou_thr", (int, float))
    if iou_thr is not None and not 0.0 < float(iou_thr) < 1.0:
        errors.append("model.iou_thr 必须在 (0, 1) 内")

    providers = need("model", "providers", (list,))
    if providers is not None and (
        not providers or not all(isinstance(item, str) for item in providers)
    ):
        errors.append("model.providers 必须是非空字符串数组")

    fps_min = need("sampler", "fps_min", (int, float))
    fps_max = need("sampler", "fps_max", (int, float))
    if fps_min is not None and float(fps_min) <= 0:
        errors.append("sampler.fps_min 必须 > 0")
    if fps_max is not None and float(fps_max) <= 0:
        errors.append("sampler.fps_max 必须 > 0")
    if fps_min is not None and fps_max is not None and float(fps_min) > float(fps_max):
        errors.append("sampler.fps_min 不能大于 sampler.fps_max")

    diff_thr = need("sampler", "diff_thr", (int, float))
    if diff_thr is not None and float(diff_thr) <= 0:
        errors.append("sampler.diff_thr 必须 > 0")

    blur_thr = need("sampler", "blur_thr", (int, float))
    if blur_thr is not None and float(blur_thr) <= 0:
        errors.append("sampler.blur_thr 必须 > 0")

    info_floor = need("sampler", "info_floor", (int, float))
    if info_floor is not None and not 0.0 <= float(info_floor) < 1.0:
        errors.append("sampler.info_floor 必须在 [0, 1) 内")

    need("recheck", "enable", (bool,))
    low = need("recheck", "conf_low", (int, float))
    high = need("recheck", "conf_high", (int, float))
    if low is not None and high is not None and not 0 < low < high < 1:
        errors.append("recheck 的置信度区间应满足 0 < conf_low < conf_high < 1")
    expand = need("recheck", "expand", (int, float))
    if expand is not None and not 1 <= expand < float("inf"):
        errors.append("recheck.expand 应为不小于 1 的有限数值")
    need("occupancy", "tile_scan", (bool,))
    need("auth", "allow_register", (bool,))

    data_dir_value = need("app", "data_dir", (str,))
    if data_dir_value is not None and not data_dir_value.strip():
        errors.append("app.data_dir 不能为空")

    log_level_value = need("app", "log_level", (str,))
    if log_level_value is not None and log_level_value.upper() not in {
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    }:
        errors.append("app.log_level 必须是 DEBUG/INFO/WARNING/ERROR/CRITICAL")

    return errors


def save_config(config: dict[str, Any], path: str | os.PathLike[str] | None = None) -> Path:
    """校验后原子写入，返回实际路径。``_load_error`` 等内部字段不会落盘。"""
    errors = validate_config(config)
    if errors:
        raise ConfigError("；".join(errors))

    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in config.items() if not key.startswith("_")}

    fd, tmp_name = tempfile.mkstemp(
        prefix=cfg_path.name + ".", suffix=".tmp", dir=str(cfg_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, cfg_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return cfg_path
