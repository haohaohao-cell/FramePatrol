import json

import pytest

from zhunxun.storage import TABLES, Database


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
