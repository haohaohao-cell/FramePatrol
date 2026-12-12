"""分级日志、按大小轮转、全局异常兜底。

日志写到 ``<data_dir>/logs/zhunxun.log``，同时输出到控制台。
重复调用 :func:`setup_logging` 会先移除本模块添加的 handler，避免 pytest
或多次启动时日志重复。
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "zhunxun"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    log_dir: str | Path,
    level: str = "INFO",
    *,
    console: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """初始化并返回项目根 logger。"""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False

    for handler in list(logger.handlers):
        if getattr(handler, "_zhunxun", False):
            logger.removeHandler(handler)
            handler.close()

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        log_path / "zhunxun.log",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    file_handler._zhunxun = True  # type: ignore[attr-defined]
    logger.addHandler(file_handler)

    if console and sys.stderr is not None:
        stream_handler = logging.StreamHandler(stream=sys.stderr)
        stream_handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        stream_handler._zhunxun = True  # type: ignore[attr-defined]
        logger.addHandler(stream_handler)

    install_excepthook(logger)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """取子 logger，例如 ``get_logger("ai_core.detector")``。"""
    if not name:
        return logging.getLogger(LOGGER_NAME)
    if name.startswith(LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def install_excepthook(logger: logging.Logger | None = None) -> None:
    """未捕获异常写日志后再交给默认 hook，方便打包后排查。"""
    root_logger = logger or logging.getLogger(LOGGER_NAME)

    def _hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        root_logger.critical("未捕获异常", exc_info=(exc_type, exc_value, exc_tb))
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook
