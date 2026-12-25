"""分级日志、按大小轮转、全局异常兜底，以及日志查询与导出。

日志写到 ``<data_dir>/logs/zhunxun.log``，同时输出到控制台；单个文件超过 5 MB 时
轮转为 ``zhunxun.log.1`` … ``zhunxun.log.5``。
重复调用 :func:`setup_logging` 会先移除本模块添加的 handler，避免 pytest
或多次启动时日志重复。

:func:`read_log_entries` 把这些文件解析成结构化记录，供界面“运行日志”页
按时间、级别、关键字查询；:func:`export_log_entries` 导出为 CSV。
"""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "zhunxun"
LOG_FILE_NAME = "zhunxun.log"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
# 与 _FORMAT 对应：时间 | 级别 | 模块 | 内容
_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| (\w+)\s* \| ([^|]+?) \| (.*)$")
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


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
        log_path / LOG_FILE_NAME,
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


# ---------------------------------------------------------------------- 查询与导出
@dataclass(frozen=True)
class LogEntry:
    """运行日志中的一条记录。

    Attributes:
        time: 时间字符串，格式 ``YYYY-MM-DD HH:MM:SS``。
        level: 级别，DEBUG / INFO / WARNING / ERROR / CRITICAL。
        source: 产生日志的模块，如 ``zhunxun.ai_core.pipeline``。
        message: 日志内容；异常堆栈等多行内容会拼在一起。
    """

    time: str
    level: str
    source: str
    message: str


def log_files(log_dir: str | Path) -> list[Path]:
    """列出日志目录里的全部日志文件，按从旧到新排序（.5 最旧，无后缀最新）。"""
    folder = Path(log_dir)
    files = [p for p in folder.glob(f"{LOG_FILE_NAME}*") if p.is_file()]

    def age(path: Path) -> int:
        suffix = path.name[len(LOG_FILE_NAME):].lstrip(".")
        return int(suffix) if suffix.isdigit() else 0

    return sorted(files, key=age, reverse=True)


def _parse_file(path: Path) -> list[LogEntry]:
    """解析单个日志文件；不符合格式的行（如异常堆栈）并入上一条。"""
    entries: list[LogEntry] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return entries
    for line in text.splitlines():
        match = _LINE_RE.match(line)
        if match:
            time, level, source, message = match.groups()
            entries.append(LogEntry(time, level.strip(), source.strip(), message))
        elif entries and line.strip():
            last = entries[-1]
            entries[-1] = LogEntry(last.time, last.level, last.source, f"{last.message}\n{line}")
    return entries


def read_log_entries(
    log_dir: str | Path,
    *,
    min_level: str | None = None,
    keyword: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int | None = 2000,
) -> list[LogEntry]:
    """读取并筛选运行日志（含已轮转的旧文件），新的在前。

    Args:
        log_dir: 日志目录，一般是 ``<data_dir>/logs``。
        min_level: 最低级别，如 ``WARNING`` 表示只看 WARNING 及以上；None 表示全部。
        keyword: 在模块名和内容里搜索（不区分大小写）。
        since: 起始时间（含），如 ``2026-12-13`` 或 ``2026-12-13 08:00:00``。
        until: 结束时间（含）；只给日期时包含当天全部记录。
        limit: 最多返回多少条；None 表示不限（导出用）。

    Returns:
        日志记录列表。目录不存在或没有日志时返回空列表。
    """
    threshold = LEVELS.index(min_level.upper()) if min_level and min_level.upper() in LEVELS else 0
    since = since.replace("T", " ") if since else None
    if until:
        until = until.replace("T", " ")
        if len(until) == 10:
            until += " 23:59:59"
    needle = keyword.lower() if keyword else None

    result: list[LogEntry] = []
    for path in log_files(log_dir):
        # 文件最后修改时间早于起始时间，里面不可能有符合条件的记录，整个跳过（省去解析几 MB 旧日志）。
        if since:
            try:
                modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            except OSError:
                continue
            if modified < since:
                continue
        for entry in _parse_file(path):
            level_rank = LEVELS.index(entry.level) if entry.level in LEVELS else 0
            if level_rank < threshold:
                continue
            if since and entry.time < since:
                continue
            if until and entry.time > until:
                continue
            if needle and needle not in entry.message.lower() and needle not in entry.source.lower():
                continue
            result.append(entry)
    result.reverse()
    return result if limit is None else result[:limit]


def export_log_entries(entries: list[LogEntry], path: str | Path) -> Path:
    """把日志记录导出为 CSV（UTF-8 带 BOM，Excel 直接打开不乱码）。

    先写临时文件再替换，目录只读或磁盘满时抛 :class:`OSError`，不会留下半个文件。

    Args:
        entries: 要导出的记录，一般是 :func:`read_log_entries` 的筛选结果。
        path: 目标文件路径。

    Returns:
        实际写入的文件路径。
    """
    target = Path(path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["时间", "级别", "模块", "内容"])
    for e in entries:
        writer.writerow([e.time, e.level, e.source, e.message])
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".log_export_", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(buf.getvalue().encode("utf-8-sig"))
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target
