import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from zhunxun.storage import TABLES, Database, StorageError


def _rule(name="测试规则", **overrides):
    rule = {
        "name": name,
        "event_type": "passage_blocked",
        "classes": [0],
        "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        "dwell_s": 3.0,
        "conf_thr": 0.4,
        "cooldown_s": 10.0,
        "severity": "high",
        "enabled": True,
    }
    rule.update(overrides)
    return rule


@pytest.fixture()
def db(tmp_path):
    database = Database(tmp_path / "test.db")
    yield database
    database.close()


def test_schema_has_eight_tables(db):
    rows = db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    names = {row["name"] for row in rows}
    assert names == set(TABLES)
    assert len(TABLES) == 8


def test_video_event_evidence_roundtrip(db, tmp_path):
    video_id = db.insert_video("D:/videos/a.mp4", fps=10, width=320, height=240, duration=8.0)
    rule_ids = db.sync_rules([_rule()])
    assert len(rule_ids) == 1

    event_id, evidence_id = db.add_event_with_evidence(
        video_id=video_id,
        rule_id=rule_ids["测试规则"],
        start_ts=1.0,
        end_ts=4.0,
        duration=3.0,
        severity="high",
        conf_avg=0.82,
        frame_no=10,
        ts=1.0,
        thumb_path="evidence/video_0001/evt.jpg",
        bbox=(10.0, 20.0, 30.0, 60.0),
        conf=0.88,
    )
    assert event_id == 1
    assert evidence_id == 1

    event = db.get_event(event_id)
    assert event["duration"] == pytest.approx(3.0)
    assert event["status"] == "pending"

    evidence = db.list_evidence(event_id)
    assert len(evidence) == 1
    assert evidence[0]["stage"] == "first"
    assert json.loads(evidence[0]["bbox"]) == [10.0, 20.0, 30.0, 60.0]

    db.update_event(event_id, end_ts=6.0, duration=5.0, conf_avg=0.8)
    assert db.get_event(event_id)["duration"] == pytest.approx(5.0)

    assert db.count("videos") == 1
    assert db.count("events") == 1
    assert db.count("evidence") == 1


def test_sync_rules_updates_existing_by_name(db):
    first = db.sync_rules([_rule(dwell_s=3)])
    second = db.sync_rules([_rule(dwell_s=9)])
    assert first["测试规则"] == second["测试规则"]
    rows = db.list_rules()
    assert len(rows) == 1
    assert rows[0]["dwell_s"] == 9


def test_cascade_delete_video_removes_events_and_evidence(db):
    video_id = db.insert_video("a.mp4", fps=10, width=320, height=240, duration=1)
    rule_id = db.sync_rules([_rule()])["测试规则"]
    db.add_event_with_evidence(
        video_id=video_id,
        rule_id=rule_id,
        start_ts=0,
        end_ts=1,
        duration=1,
        severity="high",
        conf_avg=0.5,
        frame_no=0,
        ts=0,
        thumb_path="x.jpg",
        bbox=(1, 2, 3, 4),
        conf=0.5,
    )
    with db.conn:
        db.conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
    assert db.count("events") == 0
    assert db.count("evidence") == 0


def test_settings_upsert(db):
    db.set_setting("k", "v1")
    db.set_setting("k", "v2")
    assert db.get_setting("k") == "v2"
    assert db.get_setting("missing", "fallback") == "fallback"


@pytest.mark.parametrize('kind', ['missing', 'empty', 'corrupt', 'other', 'bad_column', 'dangling'])
def test_invalid_restore_keeps_live_database(db, tmp_path, kind):
    db.insert_video('保留.mp4')
    src = tmp_path / '候选.db'
    if kind in ('empty', 'corrupt'):
        src.write_bytes(b'' if kind == 'empty' else b'not a database')
    elif kind != 'missing':
        if kind != 'other':
            db.backup(src)
        with closing(sqlite3.connect(src)) as con:
            if kind == 'other':
                con.execute('CREATE TABLE stock(item TEXT)')
            elif kind == 'bad_column':
                con.execute('ALTER TABLE videos RENAME COLUMN path TO wrong')
            else:
                con.execute('INSERT INTO evidence(event_id) VALUES(999)')
            con.commit()
    with pytest.raises(StorageError):
        db.restore_from(src)
    assert db.count('videos') == 1 and db.get_video(1)['path'] == '保留.mp4'
    assert db.count('evidence') == 0
    assert not db.conn.execute("SELECT 1 FROM sqlite_master WHERE name='stock'").fetchone()


@pytest.mark.parametrize('operation', ['open', 'replace'])
def test_failed_backup_keeps_previous_bytes(db, tmp_path, operation):
    path = tmp_path / '备份.db'
    db.set_setting('n', 'old')
    db.backup(path)
    before = path.read_bytes()
    db.set_setting('n', 'new')
    fail = (patch('zhunxun.storage.sqlite3.connect', side_effect=sqlite3.OperationalError('disk'))
            if operation == 'open' else patch('zhunxun.storage.os.replace', side_effect=OSError('busy')))
    with fail, pytest.raises(StorageError):
        db.backup(path)
    assert path.read_bytes() == before and db.get_setting('n') == 'new'
    assert not list(tmp_path.glob('.fp_*'))
    db.backup(path)
    db.set_setting('n', 'later')
    db.restore_from(path)
    assert db.get_setting('n') == 'new'


def test_reject_active_db_as_backup_and_restore(db):
    with pytest.raises(StorageError):
        db.backup(db.path)
    with pytest.raises(StorageError):
        db.restore_from(db.path)


def test_restore_legacy_snapshot_without_changing_source(db, tmp_path):
    src = db.backup(tmp_path / '旧的.db')
    with closing(sqlite3.connect(src)) as con:
        con.execute('ALTER TABLE events DROP COLUMN object_name')
    old = src.read_bytes()
    db.restore_from(src)
    assert 'object_name' in {x[1] for x in db.conn.execute('PRAGMA table_info(events)')}
    assert src.read_bytes() == old


def test_gui_restore_rejects_sample_without_admin(db, tmp_path):
    src = db.backup(tmp_path / 'sample.db')
    db.set_setting('flag', 'keep')
    with pytest.raises(StorageError, match='管理员'):
        db.restore_from(src, require_admin=True)
    assert db.get_setting('flag') == 'keep'


def test_backup_and_restore(db, tmp_path):
    video_id = db.insert_video("a.mp4", fps=10, width=320, height=240, duration=1)
    db.set_setting("k", "before")

    backup = db.backup(tmp_path / "backup" / "zhunxun.db")
    assert backup.is_file()

    db.set_setting("k", "after")
    db.restore_from(backup)
    assert db.get_setting("k") == "before"
    assert db.count("videos") == 1
    assert db.get_video(video_id)["path"] == "a.mp4"
