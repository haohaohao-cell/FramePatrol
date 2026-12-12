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
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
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
    return datetime.now().isoformat(timespec="seconds")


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
        assert self.conn is not None
        cur = self.conn.execute(
            """INSERT INTO events
               (video_id, rule_id, start_ts, end_ts, duration, severity, conf_avg, status, object_name)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (video_id, rule_id, start_ts, end_ts, duration, severity, conf_avg, status, object_name),
        )
        return int(cur.lastrowid)

    def update_event(self, event_id: int, **fields: Any) -> None:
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
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()

    def list_events(self, video_id: int | None = None) -> list[sqlite3.Row]:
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
            self.conn.execute("UPDATE events SET status = ? WHERE id = ?", (status, event_id))
            self.conn.execute(
                """INSERT INTO audit_logs(user_id, action, target, detail, created_at)
                   VALUES (?, 'event_review', ?, ?, ?)""",
                (user_id, f"event:{event_id}", status, now_iso()),
            )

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
        assert self.conn is not None
        return list(self.conn.execute(
            """SELECT a.*, u.username FROM audit_logs a
               LEFT JOIN users u ON u.id = a.user_id
               ORDER BY a.id DESC LIMIT ?""", (int(limit),)))

    def get_rule(self, rule_id: int) -> sqlite3.Row | None:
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
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

    def get_user_by_name(self, username: str) -> sqlite3.Row | None:
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    def list_users(self) -> list[sqlite3.Row]:
        assert self.conn is not None
        return list(self.conn.execute("SELECT * FROM users ORDER BY id"))

    def delete_user(self, user_id: int) -> None:
        assert self.conn is not None
        with self.conn:
            self.conn.execute("DELETE FROM users WHERE id = ?", (user_id,))

    # ------------------------------------------------------------------ 点位
    def insert_site(
        self, name: str, *, building: str | None = None, floor: str | None = None, note: str | None = None
    ) -> int:
        assert self.conn is not None
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO sites (name, building, floor, note) VALUES (?, ?, ?, ?)",
                (name, building, floor, note),
            )
        return int(cur.lastrowid)

    def update_site(self, site_id: int, **fields: Any) -> None:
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
        assert self.conn is not None
        return self.conn.execute("SELECT * FROM sites WHERE id = ?", (site_id,)).fetchone()

    def list_sites(self) -> list[sqlite3.Row]:
        assert self.conn is not None
        return list(self.conn.execute("SELECT * FROM sites ORDER BY id"))

    def delete_site(self, site_id: int) -> None:
        assert self.conn is not None
        with self.conn:
            self.conn.execute("DELETE FROM sites WHERE id = ?", (site_id,))

    # ------------------------------------------------------------------ 其它
    def count(self, table: str) -> int:
        if table not in TABLES:
            raise ValueError(f"未知表名: {table}")
        assert self.conn is not None
        row = self.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"])

    def set_setting(self, key: str, value: str) -> None:
        assert self.conn is not None
        with self.conn:
            self.conn.execute(
                """INSERT INTO settings(key, value, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value,
                                                  updated_at = excluded.updated_at""",
                (key, value, now_iso()),
            )

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        assert self.conn is not None
        row = self.conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def add_audit(self, action: str, *, user_id: int | None = None, target: str | None = None,
                  detail: str | None = None) -> int:
        assert self.conn is not None
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO audit_logs(user_id, action, target, detail, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (user_id, action, target, detail, now_iso()),
            )
        return int(cur.lastrowid)

    # ------------------------------------------------------------------ 备份
    def backup(self, destination: str | Path) -> Path:
        """在线备份到目标文件（sqlite3 backup API），返回目标路径。"""
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if self.path != ":memory:" and dst.resolve() == Path(self.path).resolve():
            raise StorageError("备份目标不能是当前数据库本身")
        if dst.exists():
            dst.unlink()
        assert self.conn is not None
        try:
            target = sqlite3.connect(dst)
            try:
                self.conn.backup(target)
            finally:
                target.close()
        except sqlite3.Error as exc:
            raise StorageError(f"备份失败: {exc}") from exc
        return dst

    def restore_from(self, source: str | Path) -> None:
        """用备份覆盖当前库。调用方应先确保没有正在写的事务。"""
        src = Path(source)
        if not src.exists():
            raise StorageError(f"备份文件不存在: {src}")
        assert self.conn is not None
        try:
            source_conn = sqlite3.connect(src)
            try:
                source_conn.backup(self.conn)
            finally:
                source_conn.close()
            self.init_schema()
        except sqlite3.Error as exc:
            raise StorageError(f"恢复失败: {exc}") from exc

    def copy_to(self, destination: str | Path) -> Path:
        """复制当前数据库文件（仅供无写入时使用）。"""
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if self.path == ":memory:":
            return self.backup(dst)
        shutil.copy2(self.path, dst)
        return dst
