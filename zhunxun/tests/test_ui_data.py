"""界面依赖的存储查询、人工复核、规则编辑与 CSV/HTML 导出。"""

from __future__ import annotations

import csv

import pytest

from zhunxun.exporter import ExportError, build_html, export_csv, export_html
from zhunxun.storage import Database

RULE = {
    "name": "通道占用", "event_type": "passage_blocked", "classes": [0, 28],
    "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]], "dwell_s": 5, "conf_thr": 0.4,
    "cooldown_s": 10, "severity": "high", "enabled": True,
}


@pytest.fixture
def db():
    database = Database(":memory:")
    site = database.insert_site("图书馆东侧通道", building="图书馆")
    vid = database.insert_video("D:/videos/东门.mp4", fps=25, width=1280, height=720,
                                duration=120, site_id=site, status="done")
    rid = database.save_rule(RULE)
    for i, sev in enumerate(("high", "high", "medium")):
        database.add_event_with_evidence(
            video_id=vid, rule_id=rid, start_ts=10 + i * 20, end_ts=18 + i * 20, duration=8,
            severity=sev, conf_avg=0.7, frame_no=250 + i * 500, ts=10 + i * 20,
            thumb_path=f"evidence/missing_{i}.jpg", bbox=(1, 2, 3, 4), conf=0.8)
    yield database
    database.close()


def test_query_events_filters_and_joins(db):
    rows = db.query_events()
    assert len(rows) == 3
    assert rows[0]["rule_name"] == "通道占用"
    assert rows[0]["site_name"] == "图书馆东侧通道"
    assert len(db.query_events(severity="medium")) == 1
    assert len(db.query_events(status="confirmed")) == 0


def test_review_updates_status_and_audit(db):
    eid = db.query_events()[0]["id"]
    db.set_event_status(eid, "false_alarm", user_id=1)
    assert db.get_event(eid)["status"] == "false_alarm"
    audit = db.list_audit()
    assert audit[0]["action"] == "event_review" and audit[0]["detail"] == "false_alarm"
    with pytest.raises(ValueError):
        db.set_event_status(eid, "unknown")


def test_event_stats_false_alarm_rate(db):
    ids = [r["id"] for r in db.query_events()]
    db.set_event_status(ids[0], "confirmed")
    db.set_event_status(ids[1], "false_alarm")
    s = db.event_stats()
    assert s["events"] == 3 and s["pending"] == 1
    assert s["false_alarm_rate"] == pytest.approx(0.5)
    assert s["by_site"][0]["name"] == "图书馆东侧通道"
    assert s["by_severity"] == {"high": 2, "medium": 1}


def test_rule_edit_and_delete_keeps_events(db):
    rid = db.list_rules()[0]["id"]
    db.save_rule({**RULE, "dwell_s": 12}, rid)
    assert db.get_rule(rid)["dwell_s"] == 12
    assert db.rules_as_dicts()[0]["classes"] == [0, 28]
    db.delete_rule(rid)
    assert db.count("rules") == 0
    assert db.count("events") == 3
    assert db.query_events()[0]["rule_name"] is None


def test_list_videos_counts_events_and_delete_cascades(db):
    v = db.list_videos()[0]
    assert v["event_count"] == 3 and v["site_name"] == "图书馆东侧通道"
    db.delete_video(v["id"])
    assert db.count("events") == 0 and db.count("evidence") == 0


def test_export_csv_readable_by_excel(db, tmp_path):
    path = export_csv(db, tmp_path / "out" / "事件.csv")
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM，Excel 不乱码
    rows = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    assert rows[0][0] == "事件ID" and len(rows) == 4
    assert rows[1][4] == "通道占用" and rows[1][9] == "高"


def test_export_html_single_file(db, tmp_path):
    html = build_html(db, tmp_path, title="测试报告", operator="admin")
    assert "测试报告" in html and "图书馆东侧通道" in html
    assert "data:image/png;base64," in html  # 图表内嵌
    assert html.count("<tr>") >= 4
    out = export_html(db, tmp_path, tmp_path / "r.html", title="测试报告")
    assert out.stat().st_size > 10_000


def test_export_to_unwritable_path_raises(db, tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    with pytest.raises(ExportError):
        export_csv(db, blocker / "a.csv")
