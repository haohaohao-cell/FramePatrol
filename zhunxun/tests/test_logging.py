"""日志查询与导出：审计日志筛选、运行日志解析/筛选/导出、审计同步写入运行日志。"""

from __future__ import annotations

import csv
import logging

import pytest

from zhunxun.exporter import ExportError, export_audit_csv
from zhunxun.logger import (
    LOG_FILE_NAME,
    export_log_entries,
    log_files,
    read_log_entries,
    setup_logging,
)
from zhunxun.storage import Database


@pytest.fixture
def db():
    database = Database(":memory:")
    yield database
    database.close()


def _seed_audit(db: Database) -> None:
    admin = db.conn.execute(
        "INSERT INTO users(username, pwd_hash, salt, role, status, created_at) "
        "VALUES ('admin', 'h', 's', 'admin', 'active', '2026-12-01T00:00:00')").lastrowid
    duty = db.conn.execute(
        "INSERT INTO users(username, pwd_hash, salt, role, status, created_at) "
        "VALUES ('duty', 'h', 's', 'operator', 'active', '2026-12-01T00:00:00')").lastrowid
    db.conn.commit()
    rows = [
        (admin, "user_login", "admin", None, "2026-12-10T08:00:00"),
        (duty, "permission_denied", "rule_update", "role=operator", "2026-12-11T09:30:00"),
        (duty, "event_review", "event:3", "confirmed", "2026-12-12T10:00:00"),
        (admin, "rule_update", "rule:1", "通道占用", "2026-12-13T23:59:00"),
    ]
    db.conn.executemany(
        "INSERT INTO audit_logs(user_id, action, target, detail, created_at) VALUES (?,?,?,?,?)",
        rows)
    db.conn.commit()


def test_query_audit_filters(db):
    """按用户、操作、日期、关键字筛选审计日志，结果新的在前。"""
    _seed_audit(db)
    assert [r["action"] for r in db.query_audit()][0] == "rule_update"
    assert {r["action"] for r in db.query_audit(username="duty")} == {
        "permission_denied", "event_review"}
    assert [r["target"] for r in db.query_audit(action="permission_denied")] == ["rule_update"]
    # 只给日期时，until 包含当天 23:59
    assert [r["action"] for r in db.query_audit(since="2026-12-13", until="2026-12-13")] == [
        "rule_update"]
    assert len(db.query_audit(since="2026-12-11", until="2026-12-12")) == 2
    assert [r["target"] for r in db.query_audit(keyword="通道")] == ["rule:1"]
    assert len(db.query_audit(limit=2)) == 2
    assert len(db.query_audit(limit=None)) == 4
    assert set(db.audit_actions()) == {"user_login", "permission_denied", "event_review",
                                       "rule_update"}


def test_query_audit_keyword_is_literal(db):
    """关键字里的 % 和 _ 按字面匹配，不当作 SQL 通配符。"""
    db.add_audit("rule_update", target="rule:1", detail="完成 100%")
    db.add_audit("rule_update", target="rule:2", detail="正常")
    db.add_audit("note", target="a_b", detail=None)
    assert [r["target"] for r in db.query_audit(keyword="%")] == ["rule:1"]
    assert [r["target"] for r in db.query_audit(keyword="a_b")] == ["a_b"]
    assert db.query_audit(keyword="x_y") == []


def test_export_audit_csv_has_chinese_labels(db, tmp_path):
    """审计导出为 Excel 可读的 CSV，带中文操作说明。"""
    _seed_audit(db)
    path = export_audit_csv(db.query_audit(limit=None), tmp_path / "审计.csv",
                            {"permission_denied": "越权被拒"})
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))
    assert rows[0][:5] == ["ID", "时间", "用户", "操作", "操作说明"]
    assert ["duty", "permission_denied", "越权被拒"] in [r[2:5] for r in rows[1:]]


def test_export_audit_to_unwritable_path_raises(db, tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    with pytest.raises(ExportError):
        export_audit_csv([], blocker / "a.csv")


def _write_log(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_log_entries_parses_filters_and_rotated_files(tmp_path):
    """解析含轮转文件的运行日志：级别、日期、关键字筛选，堆栈并入上一条，新的在前。"""
    _write_log(tmp_path / f"{LOG_FILE_NAME}.1", [
        "2026-12-10 08:00:00 | INFO    | zhunxun | 资源自检通过",
        "2026-12-10 08:00:05 | ERROR   | zhunxun.ui.worker | 后台处理失败",
        "Traceback (most recent call last):",
        '  File "x.py", line 1, in <module>',
        "ValueError: boom",
    ])
    _write_log(tmp_path / LOG_FILE_NAME, [
        "2026-12-13 09:00:00 | INFO    | zhunxun.ai_core.pipeline | 视频处理完成",
        "2026-12-13 09:00:01 | WARNING | zhunxun.audit | 审计 permission_denied user=2",
    ])
    assert [p.name for p in log_files(tmp_path)] == [f"{LOG_FILE_NAME}.1", LOG_FILE_NAME]

    entries = read_log_entries(tmp_path)
    assert [e.time for e in entries] == [
        "2026-12-13 09:00:01", "2026-12-13 09:00:00", "2026-12-10 08:00:05", "2026-12-10 08:00:00"]
    error = entries[2]
    assert error.level == "ERROR" and "ValueError: boom" in error.message

    assert [e.level for e in read_log_entries(tmp_path, min_level="WARNING")] == [
        "WARNING", "ERROR"]
    assert len(read_log_entries(tmp_path, since="2026-12-13", until="2026-12-13")) == 2
    assert [e.source for e in read_log_entries(tmp_path, keyword="PIPELINE")] == [
        "zhunxun.ai_core.pipeline"]
    assert len(read_log_entries(tmp_path, limit=1)) == 1
    assert read_log_entries(tmp_path / "missing") == []


def test_read_log_entries_skips_files_older_than_since(tmp_path):
    """最后修改时间早于起始日期的轮转文件直接跳过（不会漏掉当天的记录）。"""
    import os
    from datetime import datetime

    old = tmp_path / f"{LOG_FILE_NAME}.1"
    _write_log(old, ["2026-12-01 08:00:00 | INFO    | zhunxun | 很早的记录"])
    stamp = datetime(2026, 12, 1, 8, 0, 0).timestamp()
    os.utime(old, (stamp, stamp))
    _write_log(tmp_path / LOG_FILE_NAME, ["2026-12-13 09:00:00 | INFO    | zhunxun | 今天的记录"])
    assert [e.message for e in read_log_entries(tmp_path, since="2026-12-10")] == ["今天的记录"]
    assert len(read_log_entries(tmp_path, since="2026-12-01")) == 2


def test_export_log_entries_csv(tmp_path):
    _write_log(tmp_path / LOG_FILE_NAME, [
        "2026-12-13 09:00:00 | INFO    | zhunxun | 你好",
    ])
    out = export_log_entries(read_log_entries(tmp_path), tmp_path / "out" / "运行日志.csv")
    rows = list(csv.reader(out.read_text(encoding="utf-8-sig").splitlines()))
    assert rows == [["时间", "级别", "模块", "内容"], ["2026-12-13 09:00:00", "INFO", "zhunxun", "你好"]]


def test_audit_is_mirrored_into_runtime_log(tmp_path):
    """写审计时同步写运行日志；越权记为 WARNING，能在运行日志里查到。"""
    log_dir = tmp_path / "logs"
    logger = setup_logging(log_dir, "INFO", console=False)
    try:
        db = Database(tmp_path / "z.db")
        db.add_audit("permission_denied", user_id=2, target="video_delete", detail="role=operator")
        db.add_audit("rule_update", user_id=1, target="rule:1")
        db.close()
        for handler in logger.handlers:
            handler.flush()
        warnings = read_log_entries(log_dir, min_level="WARNING", keyword="permission_denied")
        assert len(warnings) == 1 and warnings[0].source == "zhunxun.audit"
        assert read_log_entries(log_dir, keyword="rule:1")
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        logging.getLogger("zhunxun").handlers.clear()
