"""SQLite 存储层：8 张表、事务、事件/证据写入、备份恢复。

本阶段只实现最小链路需要的写入与查询，但表结构已按交接文档 §5 一次建全，
后续 CRUD、权限、统计视图可以直接复用。

约定
----
* 所有时间戳（events.start_ts 等）是**相对视频开头的秒数**，float。
* 所有 ``created_at`` / ``imported_at`` 是本地时间 ISO 字符串。
* 证据路径存相对 ``data_dir`` 的 POSIX 路径，换机器/换盘符仍可用。
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Self

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT UNIQUE NOT NULL,
  pwd_hash TEXT NOT NULL, salt TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('operator','admin')),
  status TEXT NOT NULL DEFAULT 'active',
  created_at TEXT NOT NULL, last_login TEXT);

CREATE TABLE IF NOT EXISTS sites (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL, building TEXT, floor TEXT, note TEXT);

CREATE TABLE IF NOT EXISTS videos (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  site_id INTEGER REFERENCES sites(id) ON DELETE SET NULL,
  path TEXT NOT NULL, fps REAL, width INTEGER, height INTEGER,
  duration REAL, status TEXT DEFAULT 'pending',
  progress REAL DEFAULT 0, imported_by INTEGER, imported_at TEXT);

CREATE TABLE IF NOT EXISTS rules (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL, event_type TEXT NOT NULL,
  classes TEXT NOT NULL,
  polygon TEXT NOT NULL,
  dwell_s REAL NOT NULL, conf_thr REAL NOT NULL,
  cooldown_s REAL NOT NULL, severity TEXT NOT NULL, enabled INTEGER DEFAULT 1);

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id INTEGER REFERENCES videos(id) ON DELETE CASCADE,
  rule_id INTEGER REFERENCES rules(id),
  start_ts REAL, end_ts REAL, duration REAL,
  severity TEXT, conf_avg REAL, object_name TEXT,
  status TEXT DEFAULT 'pending');

CREATE TABLE IF NOT EXISTS evidence (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER REFERENCES events(id) ON DELETE CASCADE,
  frame_no INTEGER, ts REAL, thumb_path TEXT,
  bbox TEXT, conf REAL, stage TEXT);

CREATE TABLE IF NOT EXISTS audit_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER, action TEXT NOT NULL, target TEXT,
  detail TEXT, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS settings (
  key TEXT PRIMARY KEY, value TEXT, updated_at TEXT);

CREATE INDEX IF NOT EXISTS idx_events_video_ts ON events(video_id, start_ts);
CREATE INDEX IF NOT EXISTS idx_evidence_event ON evidence(event_id);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at);
"""

TABLES = (
    "users",
    "sites",
    "videos",
    "rules",
    "events",
    "evidence",
    "audit_logs",
    "settings",
)


def now_iso() -> str:
    """当前时间的 ISO 字符串（精确到秒），数据库里所有时间字段都用它。"""
    return datetime.now().isoformat(timespec="seconds")


# 审计记录同时写进运行日志（logs/zhunxun.log），日志文件里能看到完整的操作时间线。
_audit_log = logging.getLogger("zhunxun.audit")


def _log_audit(action: str, user_id: int | None, target: str | None, detail: str | None) -> None:
    """把一条审计记录同步写到运行日志；越权、登录失败记为 WARNING。"""
    level = logging.WARNING if action in {"permission_denied", "login_failed"} else logging.INFO
    _audit_log.log(level, "审计 %s user=%s target=%s detail=%s", action, user_id, target or "-",
                   (detail or "-")[:200])


class StorageError(RuntimeError):
    """数据库打开、写入或备份失败。"""


class Database:
    """单连接 SQLite 封装。GUI 后续可换成每线程一连接，接口不变。"""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self.conn = sqlite3.connect(self.path, timeout=10.0)
        except sqlite3.Error as exc:
            raise StorageError(f"无法打开数据库 {self.path}: {exc}") from exc
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 10000")
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA synchronous = NORMAL")
        self.init_schema()

    # ------------------------------------------------------------------ 基础
    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """关闭数据库连接；可重复调用。"""
        if getattr(self, "conn", None) is not None:
            self.conn.close()
            self.conn = None  # type: ignore[assignment]

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """显式事务；异常回滚。不要嵌套使用。"""
        assert self.conn is not None
        try:
            yield self.conn
        except Exception:
            self.conn.rollback()
            raise
        else:
            self.conn.commit()

    def init_schema(self) -> None:
        """建表（已存在则跳过），并为旧数据库补上新增字段（如 events.object_name），保证老库能直接升级。"""
        assert self.conn is not None
        try:
            self.conn.executescript(SCHEMA)
            with self.transaction():
                self.conn.execute("BEGIN IMMEDIATE")
                if "object_name" not in {row["name"] for row in self.conn.execute("PRAGMA table_info(events)")}:
                    self.conn.execute("ALTER TABLE events ADD COLUMN object_name TEXT")
        except sqlite3.Error as exc:
            raise StorageError(f"建表失败: {exc}") from exc

    # ------------------------------------------------------------------ 视频
    def insert_video(
        self,
        path: str,
        *,
        fps: float | None = None,
        width: int | None = None,
        height: int | None = None,
        duration: float | None = None,
        site_id: int | None = None,
        imported_by: int | None = None,
        status: str = "pending",
    ) -> int:
        """登记一段导入的视频，返回视频记录 ID。

        Args:
            path: 视频文件的绝对路径（只记路径，不复制文件）。
            fps / width / height / duration: 视频参数，导入时读首帧得到。
            site_id: 所属点位 ID。
            imported_by: 导入人用户 ID。
            status: 处理状态，pending / processing / done / failed / cancelled。
        """
        assert self.conn is not None
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO videos
                   (site_id, path, fps, width, height, duration, status,
                    progress, imported_by, imported_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
                (
                    site_id,
                    str(path),
                    fps,
                    width,
                    height,
                    duration,
                    status,
                    imported_by,
                    now_iso(),
                ),
            )
        return int(cur.lastrowid)

    def update_video(self, video_id: int, **fields: Any) -> None:
        """更新视频记录的部分字段（状态、进度等）；只允许白名单内的字段，防止拼接任意 SQL。"""
        allowed = {"site_id", "path", "fps", "width", "height", "duration", "status", "progress"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"不支持更新 videos 字段: {sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{key} = ?" for key in fields)
        assert self.conn is not None
        with self.conn:
            self.conn.execute(
                f"UPDATE videos SET {assignments} WHERE id = ?",
                (*fields.values(), video_id),
            )

    def get_video(self, video_id: int) -> sqlite3.Row | None:
        """按 ID 取视频记录，不存在返回 None。"""
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()

    # ------------------------------------------------------------------ 规则
    def sync_rules(self, rule_dicts: list[dict[str, Any]]) -> dict[str, int]:
        """把 rules.json 同步进 rules 表，按 name 去重，返回 name -> DB id。

        events.rule_id 有外键约束，所以事件入库前必须先把规则落库。
        """
        ids: dict[str, int] = {}
        assert self.conn is not None
        with self.conn:
            for rule in rule_dicts:
                name = str(rule["name"])
                payload = (
                    str(rule["event_type"]),
                    json.dumps(rule["classes"], ensure_ascii=False),
                    json.dumps(rule["polygon"]),
                    float(rule["dwell_s"]),
                    float(rule["conf_thr"]),
                    float(rule["cooldown_s"]),
                    str(rule["severity"]),
                    1 if rule.get("enabled", True) else 0,
                )
                row = self.conn.execute("SELECT id FROM rules WHERE name = ?", (name,)).fetchone()
                if row is None:
                    cur = self.conn.execute(
                        """INSERT INTO rules
                           (name, event_type, classes, polygon, dwell_s, conf_thr,
                            cooldown_s, severity, enabled)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (name, *payload),
                    )
                    ids[name] = int(cur.lastrowid)
                else:
                    self.conn.execute(
                        """UPDATE rules
                           SET event_type = ?, classes = ?, polygon = ?, dwell_s = ?,
                               conf_thr = ?, cooldown_s = ?, severity = ?, enabled = ?
                           WHERE id = ?""",
                        (*payload, row["id"]),
                    )
                    ids[name] = int(row["id"])
        return ids

    def list_rules(self) -> list[sqlite3.Row]:
        """列出全部规则（按 ID 排序）。"""
        assert self.conn is not None
        return list(self.conn.execute("SELECT * FROM rules ORDER BY id"))

    # ------------------------------------------------------------------ 事件
    def insert_event(
        self,
        video_id: int,
        rule_id: int | None,
        start_ts: float,
        end_ts: float,
        duration: float,
        severity: str | None,
        conf_avg: float | None,
        *,
        status: str = "pending",
        object_name: str | None = None,
    ) -> int:
        """插入一条事件记录，返回事件 ID（一般通过 :meth:`add_event_with_evidence` 调用）。

        Args:
            video_id: 所属视频。
            rule_id: 触发的规则。
            start_ts / end_ts / duration: 开始、结束时间和持续时长（秒）。
            severity: 告警等级。
            conf_avg: 平均置信度。
            status: 复核状态，默认 pending（待复核）。
            object_name: 触发事件的目标类别名，如 person、suitcase、unknown_object。
        """
        assert self.conn is not None
        cur = self.conn.execute(
            """INSERT INTO events
               (video_id, rule_id, start_ts, end_ts, duration, severity, conf_avg, status, object_name)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (video_id, rule_id, start_ts, end_ts, duration, severity, conf_avg, status, object_name),
        )
        return int(cur.lastrowid)

    def update_event(self, event_id: int, **fields: Any) -> None:
        """更新事件的部分字段（结束时间、时长、复核状态等）；只允许白名单内的字段。"""
        allowed = {"rule_id", "start_ts", "end_ts", "duration", "severity", "conf_avg", "status",
                   "object_name"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"不支持更新 events 字段: {sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{key} = ?" for key in fields)
        assert self.conn is not None
        with self.conn:
            self.conn.execute(
                f"UPDATE events SET {assignments} WHERE id = ?",
                (*fields.values(), event_id),
            )

    def insert_evidence(
        self,
        event_id: int,
        *,
        frame_no: int | None,
        ts: float | None,
        thumb_path: str,
        bbox: tuple[float, float, float, float] | list[float] | None,
        conf: float | None,
        stage: str = "first",
    ) -> int:
        """为事件插入一张证据图记录，返回证据 ID。

        Args:
            event_id: 所属事件。
            frame_no / ts: 证据帧的帧号和时间（秒）。
            thumb_path: 证据图路径（相对数据目录）。
            bbox: 目标框 (x1, y1, x2, y2)。
            conf: 该帧置信度。
            stage: 证据阶段，first 表示事件刚成立时的那一帧。
        """
        assert self.conn is not None
        bbox_json = json.dumps(bbox) if bbox is not None else None
        cur = self.conn.execute(
            """INSERT INTO evidence
               (event_id, frame_no, ts, thumb_path, bbox, conf, stage)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (event_id, frame_no, ts, thumb_path, bbox_json, conf, stage),
        )
        return int(cur.lastrowid)

    def add_event_with_evidence(
        self,
        *,
        video_id: int,
        rule_id: int | None,
        start_ts: float,
        end_ts: float,
        duration: float,
        severity: str,
        conf_avg: float,
        frame_no: int,
        ts: float,
        thumb_path: str,
        bbox: tuple[float, float, float, float] | None,
        conf: float,
        stage: str = "first",
        object_name: str | None = None,
    ) -> tuple[int, int]:
        """事件 + 证据同事务写入，避免只留事件没有证据。"""
        with self.transaction():
            event_id = self.insert_event(
                video_id,
                rule_id,
                start_ts,
                end_ts,
                duration,
                severity,
                conf_avg,
                object_name=object_name,
            )
            evidence_id = self.insert_evidence(
                event_id,
                frame_no=frame_no,
                ts=ts,
                thumb_path=thumb_path,
                bbox=bbox,
                conf=conf,
                stage=stage,
            )
        return event_id, evidence_id

    def get_event(self, event_id: int) -> sqlite3.Row | None:
        """按 ID 取事件记录，不存在返回 None。"""
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()

    def list_events(self, video_id: int | None = None) -> list[sqlite3.Row]:
        """列出事件（可只看某个视频），按视频、再按开始时间排序。"""
        assert self.conn is not None
        if video_id is None:
            rows = self.conn.execute(
                "SELECT * FROM events ORDER BY video_id, start_ts"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM events WHERE video_id = ? ORDER BY start_ts", (video_id,)
            ).fetchall()
        return list(rows)

    def list_evidence(self, event_id: int) -> list[sqlite3.Row]:
        """列出某事件的全部证据图记录。"""
        assert self.conn is not None
        return list(
            self.conn.execute(
                "SELECT * FROM evidence WHERE event_id = ? ORDER BY id", (event_id,)
            )
        )

    # ------------------------------------------------------------------ 界面查询
    def list_videos(self) -> list[sqlite3.Row]:
        """视频列表（含站点名、事件数），按导入时间倒序。"""
        assert self.conn is not None
        return list(
            self.conn.execute(
                """SELECT v.*, s.name AS site_name,
                          (SELECT COUNT(*) FROM events e WHERE e.video_id = v.id) AS event_count
                   FROM videos v LEFT JOIN sites s ON s.id = v.site_id
                   ORDER BY v.id DESC"""
            )
        )

    def delete_video(self, video_id: int) -> None:
        """删除视频；事件与证据记录随外键级联删除。"""
        assert self.conn is not None
        with self.conn:
            self.conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))

    def delete_video_audited(self, video_id: int, *, user_id: int | None, detail: str | None) -> None:
        """删除视频并写 ``video_delete`` 审计，两步在同一事务里：要么都成功，要么都不生效。

        Args:
            video_id: 要删除的视频记录 ID。
            user_id: 执行删除的用户 ID，写入审计。
            detail: 审计详情（一般是原视频路径）。
        """
        assert self.conn is not None
        with self.conn:
            self.conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
            self.conn.execute(
                """INSERT INTO audit_logs(user_id, action, target, detail, created_at)
                   VALUES (?, 'video_delete', ?, ?, ?)""",
                (user_id, f"video:{video_id}", detail, now_iso()),
            )
        _log_audit("video_delete", user_id, f"video:{video_id}", detail)

    def query_events(
        self,
        *,
        status: str | None = None,
        video_id: int | None = None,
        rule_id: int | None = None,
        severity: str | None = None,
        limit: int | None = None,
    ) -> list[sqlite3.Row]:
        """带筛选的事件列表，附带规则名、事件类型、视频路径、站点名。"""
        assert self.conn is not None
        where: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("e.status", status),
            ("e.video_id", video_id),
            ("e.rule_id", rule_id),
            ("e.severity", severity),
        ):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        sql = """SELECT e.*, r.name AS rule_name, r.event_type, v.path AS video_path,
                        s.name AS site_name
                 FROM events e
                 LEFT JOIN rules r ON r.id = e.rule_id
                 LEFT JOIN videos v ON v.id = e.video_id
                 LEFT JOIN sites s ON s.id = v.site_id"""
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY e.video_id DESC, e.start_ts"
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))
        return list(self.conn.execute(sql, params))

    def get_event_detail(self, event_id: int) -> sqlite3.Row | None:
        """取事件详情：事件字段 + 规则名称/区域/类型 + 视频路径与参数 + 点位名，详情页一次查齐。"""
        rows = self.conn.execute(
            """SELECT e.*, r.name AS rule_name, r.event_type, r.polygon, r.dwell_s,
                      v.path AS video_path, v.fps, v.width, v.height, s.name AS site_name
               FROM events e
               LEFT JOIN rules r ON r.id = e.rule_id
               LEFT JOIN videos v ON v.id = e.video_id
               LEFT JOIN sites s ON s.id = v.site_id
               WHERE e.id = ?""",
            (event_id,),
        ).fetchone()
        return rows

    def set_event_status(self, event_id: int, status: str, *, user_id: int | None = None) -> None:
        """人工复核：pending / confirmed / false_alarm，同事务写审计。"""
        if status not in {"pending", "confirmed", "false_alarm"}:
            raise ValueError(f"非法事件状态: {status}")
        assert self.conn is not None
        with self.conn:
            updated = self.conn.execute("UPDATE events SET status = ? WHERE id = ?", (status, event_id))
            if updated.rowcount != 1:
                raise StorageError('该事件已不存在，请返回列表重新选择。')
            self.conn.execute(
                """INSERT INTO audit_logs(user_id, action, target, detail, created_at)
                   VALUES (?, 'event_review', ?, ?, ?)""",
                (user_id, f"event:{event_id}", status, now_iso()),
            )
        _log_audit("event_review", user_id, f"event:{event_id}", status)

    def event_stats(self) -> dict[str, Any]:
        """统计页与报告用的汇总数据。"""
        assert self.conn is not None
        c = self.conn
        by_status = {r["status"]: r["n"] for r in c.execute(
            "SELECT status, COUNT(*) AS n FROM events GROUP BY status")}
        by_type = [dict(r) for r in c.execute(
            """SELECT COALESCE(r.name, '未知规则') AS name, COUNT(*) AS n
               FROM events e LEFT JOIN rules r ON r.id = e.rule_id
               GROUP BY e.rule_id ORDER BY n DESC""")]
        by_severity = {r["severity"] or "unknown": r["n"] for r in c.execute(
            "SELECT severity, COUNT(*) AS n FROM events GROUP BY severity")}
        by_site = [dict(r) for r in c.execute(
            """SELECT COALESCE(s.name, '未分配点位') AS name, COUNT(e.id) AS n
               FROM events e JOIN videos v ON v.id = e.video_id
               LEFT JOIN sites s ON s.id = v.site_id
               GROUP BY v.site_id ORDER BY n DESC""")]
        by_date = [dict(r) for r in c.execute(
            """SELECT substr(v.imported_at, 1, 10) AS day, COUNT(e.id) AS n
               FROM events e JOIN videos v ON v.id = e.video_id
               GROUP BY day ORDER BY day""")]
        reviewed = by_status.get("confirmed", 0) + by_status.get("false_alarm", 0)
        return {
            "videos": self.count("videos"),
            "events": sum(by_status.values()),
            "pending": by_status.get("pending", 0),
            "confirmed": by_status.get("confirmed", 0),
            "false_alarm": by_status.get("false_alarm", 0),
            "false_alarm_rate": by_status.get("false_alarm", 0) / reviewed if reviewed else 0.0,
            "by_type": by_type,
            "by_severity": by_severity,
            "by_site": by_site,
            "by_date": by_date,
            "duration_total": float(c.execute(
                "SELECT COALESCE(SUM(duration), 0) AS s FROM videos").fetchone()["s"]),
        }

    def list_audit(self, limit: int = 500) -> list[sqlite3.Row]:
        """最近的审计记录（新的在前），附带操作人用户名。"""
        return self.query_audit(limit=limit)

    def query_audit(
        self,
        *,
        username: str | None = None,
        action: str | None = None,
        since: str | None = None,
        until: str | None = None,
        keyword: str | None = None,
        limit: int | None = 500,
    ) -> list[sqlite3.Row]:
        """按条件查询审计日志（新的在前）。

        Args:
            username: 只看这个用户的操作（精确匹配）。
            action: 只看这类操作，如 ``login_failed``、``permission_denied``。
            since: 起始时间（含），ISO 格式字符串，如 ``2026-12-13`` 或 ``2026-12-13T08:00:00``。
            until: 结束时间（含当天），ISO 格式字符串；只给日期时包含当天全部记录。
            keyword: 在对象、详情、操作名里模糊搜索。
            limit: 最多返回多少条；None 表示不限（导出用）。

        Returns:
            审计记录列表，每行含 audit_logs 全部字段和 ``username``。
        """
        assert self.conn is not None
        where, params = [], []
        if username:
            where.append("u.username = ?")
            params.append(username)
        if action:
            where.append("a.action = ?")
            params.append(action)
        if since:
            where.append("a.created_at >= ?")
            params.append(since)
        if until:
            # 只给日期时补到当天最后一刻，ISO 字符串可直接按字典序比较。
            params.append(until if "T" in until else f"{until}T23:59:59")
            where.append("a.created_at <= ?")
        if keyword:
            # 转义 LIKE 通配符：用户搜“100%”时按字面匹配，而不是匹配全部记录。
            escaped = keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where.append("(a.target LIKE ? ESCAPE '\\' OR a.detail LIKE ? ESCAPE '\\' "
                         "OR a.action LIKE ? ESCAPE '\\')")
            like = f"%{escaped}%"
            params.extend([like, like, like])
        sql = ("SELECT a.*, u.username FROM audit_logs a LEFT JOIN users u ON u.id = a.user_id"
               + (" WHERE " + " AND ".join(where) if where else "")
               + " ORDER BY a.id DESC")
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        return list(self.conn.execute(sql, params))

    def audit_actions(self) -> list[str]:
        """审计日志里出现过的全部操作类型（筛选下拉框用）。"""
        assert self.conn is not None
        return [r[0] for r in self.conn.execute(
            "SELECT DISTINCT action FROM audit_logs ORDER BY action")]

    def get_rule(self, rule_id: int) -> sqlite3.Row | None:
        """按 ID 取规则，不存在返回 None。"""
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM rules WHERE id = ?", (rule_id,)).fetchone()

    def save_rule(self, rule: dict[str, Any], rule_id: int | None = None) -> int:
        """新增或更新一条规则（界面编辑器用）。"""
        assert self.conn is not None
        payload = (
            str(rule["name"]), str(rule["event_type"]),
            json.dumps(list(rule["classes"])), json.dumps([list(p) for p in rule["polygon"]]),
            float(rule["dwell_s"]), float(rule["conf_thr"]), float(rule["cooldown_s"]),
            str(rule["severity"]), 1 if rule.get("enabled", True) else 0,
        )
        with self.conn:
            if rule_id is None:
                cur = self.conn.execute(
                    """INSERT INTO rules (name, event_type, classes, polygon, dwell_s, conf_thr,
                                          cooldown_s, severity, enabled)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", payload)
                return int(cur.lastrowid)
            self.conn.execute(
                """UPDATE rules SET name=?, event_type=?, classes=?, polygon=?, dwell_s=?,
                       conf_thr=?, cooldown_s=?, severity=?, enabled=? WHERE id=?""",
                (*payload, rule_id))
            return rule_id

    def delete_rule(self, rule_id: int) -> None:
        """删除规则；已有事件的 rule_id 置空，保留历史。"""
        assert self.conn is not None
        with self.conn:
            self.conn.execute("UPDATE events SET rule_id = NULL WHERE rule_id = ?", (rule_id,))
            self.conn.execute("DELETE FROM rules WHERE id = ?", (rule_id,))

    def rules_as_dicts(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        """把 rules 表还原成 rules.json 格式，供流水线加载。"""
        out = []
        for row in self.list_rules():
            if enabled_only and not row["enabled"]:
                continue
            out.append({
                "name": row["name"], "event_type": row["event_type"],
                "classes": json.loads(row["classes"]), "polygon": json.loads(row["polygon"]),
                "dwell_s": row["dwell_s"], "conf_thr": row["conf_thr"],
                "cooldown_s": row["cooldown_s"], "severity": row["severity"],
                "enabled": bool(row["enabled"]),
            })
        return out

    # ------------------------------------------------------------------ 用户
    def get_user(self, user_id: int) -> sqlite3.Row | None:
        """按 ID 取用户记录（含密码哈希，只供服务层使用）。"""
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

    def get_user_by_name(self, username: str) -> sqlite3.Row | None:
        """按用户名精确查找（区分大小写，登录用）。"""
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    def find_user_ignore_case(self, username: str) -> sqlite3.Row | None:
        """按用户名查找，不区分英文大小写（查重用，防止注册 Admin 冒充 admin）。"""
        assert self.conn is not None
        return self.conn.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE", (username,)).fetchone()

    def list_users(self) -> list[sqlite3.Row]:
        """列出全部用户（含密码哈希，只供服务层使用；界面请用 AuthManager.list_users）。"""
        assert self.conn is not None
        return list(self.conn.execute("SELECT * FROM users ORDER BY id"))

    def delete_user(self, user_id: int) -> None:
        """删除用户记录。"""
        assert self.conn is not None
        with self.conn:
            self.conn.execute("DELETE FROM users WHERE id = ?", (user_id,))

    # ------------------------------------------------------------------ 点位
    def insert_site(
        self, name: str, *, building: str | None = None, floor: str | None = None, note: str | None = None
    ) -> int:
        """新建点位（如“图书馆一楼东侧通道”），返回点位 ID。"""
        assert self.conn is not None
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO sites (name, building, floor, note) VALUES (?, ?, ?, ?)",
                (name, building, floor, note),
            )
        return int(cur.lastrowid)

    def update_site(self, site_id: int, **fields: Any) -> None:
        """更新点位的名称、楼栋、楼层或备注。"""
        allowed = {"name", "building", "floor", "note"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"不支持更新 sites 字段: {sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{key} = ?" for key in fields)
        assert self.conn is not None
        with self.conn:
            self.conn.execute(
                f"UPDATE sites SET {assignments} WHERE id = ?",
                (*fields.values(), site_id),
            )

    def get_site(self, site_id: int) -> sqlite3.Row | None:
        """按 ID 取点位，不存在返回 None。"""
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM sites WHERE id = ?", (site_id,)).fetchone()

    def list_sites(self) -> list[sqlite3.Row]:
        """列出全部点位。"""
        assert self.conn is not None
        return list(self.conn.execute("SELECT * FROM sites ORDER BY id"))

    def delete_site(self, site_id: int) -> None:
        """删除点位；关联视频的点位字段置空。"""
        assert self.conn is not None
        with self.conn:
            self.conn.execute("DELETE FROM sites WHERE id = ?", (site_id,))

    # ------------------------------------------------------------------ 其它
    def count(self, table: str) -> int:
        """统计某张表的行数；表名必须在白名单内，防止 SQL 注入。"""
        if table not in TABLES:
            raise ValueError(f"未知表名: {table}")
        assert self.conn is not None
        row = self.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"])

    def set_setting(self, key: str, value: str) -> None:
        """写入一条键值设置（如空场参考图），已存在则覆盖。"""
        assert self.conn is not None
        with self.conn:
            self.conn.execute(
                """INSERT INTO settings(key, value, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value,
                                                  updated_at = excluded.updated_at""",
                (key, value, now_iso()),
            )

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        """读取键值设置，不存在时返回 default。"""
        assert self.conn is not None
        row = self.conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def add_audit(self, action: str, *, user_id: int | None = None, target: str | None = None,
                  detail: str | None = None) -> int:
        """写一条审计记录并同步到运行日志，返回记录 ID。

        Args:
            action: 操作类型，如 ``user_login``、``rule_update``、``permission_denied``。
            user_id: 操作人 ID；未登录（如登录失败、自助注册）时为 None。
            target: 操作对象，如 ``rule:3``、``video:12`` 或用户名。
            detail: 补充说明。
        """
        assert self.conn is not None
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO audit_logs(user_id, action, target, detail, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (user_id, action, target, detail, now_iso()),
            )
        _log_audit(action, user_id, target, detail)
        return int(cur.lastrowid)

    # ------------------------------------------------------------------ 备份
    def _check_transfer_path(self, path: Path) -> None:
        if self.conn is None or self.conn.in_transaction:
            raise StorageError('数据库已关闭或有未提交的操作，请稍后再试。')
        if self.path != ':memory:':
            live = Path(self.path)
            if live.resolve() == path.resolve() or (path.exists() and live.samefile(path)):
                raise StorageError('不能将当前数据库本身选作备份文件。')

    @staticmethod
    def _validate_snapshot(snapshot: sqlite3.Connection) -> None:
        """校验独立快照，先识别帧巡表结构，再允许旧版字段升级。"""
        if snapshot.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise StorageError('备份完整性检查失败。')
        tables = {r[0] for r in snapshot.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        if tables != set(TABLES):
            raise StorageError('不是兼容的帧巡备份：八张业务表不匹配。')
        with closing(sqlite3.connect(':memory:')) as expected:
            expected.executescript(SCHEMA)
            for table in TABLES:
                sql = f'PRAGMA table_info({table})'
                required = {r[1]: (r[2], r[3], r[5]) for r in expected.execute(sql)}
                actual = {r[1]: (r[2], r[3], r[5]) for r in snapshot.execute(sql)}
                if table == 'events' and 'object_name' not in actual:
                    snapshot.execute('ALTER TABLE events ADD COLUMN object_name TEXT')
                    actual['object_name'] = ('TEXT', 0, 0)
                fk = f'PRAGMA foreign_key_list({table})'
                if actual != required or set(expected.execute(fk)) != set(snapshot.execute(fk)):
                    raise StorageError(f'帧巡备份不兼容：{table} 的字段或关联关系不符。')
        if snapshot.execute('PRAGMA foreign_key_check').fetchone() is not None:
            raise StorageError('备份存在失效外键，已停止操作。')

    def backup(self, destination: str | Path) -> Path:
        """写入同目录临时库，验证完成并关闭后才替换目标文件。"""
        dst = Path(destination)
        temp = None
        try:
            self._check_transfer_path(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dst.parent, prefix='.fp_', suffix='.db', delete=False) as f:
                temp = Path(f.name)
            with closing(sqlite3.connect(temp)) as target:
                self.conn.backup(target)
                target.execute('PRAGMA journal_mode=DELETE')
                self._validate_snapshot(target)
                target.commit()
            if any(Path(str(dst) + ext).exists() for ext in ('-wal', '-shm', '-journal')):
                raise StorageError('目标仍有关联日志，请关闭占用程序或另选文件。')
            os.replace(temp, dst)
            return dst
        except (OSError, sqlite3.Error) as exc:
            raise StorageError(f'备份失败，原备份未覆盖：{exc}') from exc
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def restore_from(self, source: str | Path, *, require_admin: bool = False) -> None:
        """只读打开源库，先在隔离快照中验证和升级，最后才替换当前库。"""
        src = Path(source)
        try:
            self._check_transfer_path(src)
            if not src.is_file() or not src.stat().st_size:
                raise StorageError('备份文件不存在或为空。')
            with closing(sqlite3.connect('')) as snapshot:
                with closing(sqlite3.connect(src.resolve().as_uri() + '?mode=ro', uri=True)) as origin:
                    origin.backup(snapshot)
                self._validate_snapshot(snapshot)
                if require_admin and not snapshot.execute(
                        "SELECT 1 FROM users WHERE role='admin' AND status='active' LIMIT 1").fetchone():
                    raise StorageError('备份没有可用的管理员账号，不能用于恢复运行库。')
                snapshot.executescript(SCHEMA)
                snapshot.commit()
                snapshot.backup(self.conn)
        except (OSError, sqlite3.Error) as exc:
            raise StorageError(f'无法恢复帧巡备份：{exc}') from exc

    def copy_to(self, destination: str | Path) -> Path:
        """通过在线快照复制，包含已提交但仍在 WAL 中的数据。"""
        return self.backup(destination)
