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


def test_html_empty_video_excludes_other_video_stats(db, tmp_path, monkeypatch):
    """另一片有误报和待处理时，空视频仍应显示零告警、零待复核和未定义。"""
    from zhunxun import viz
    db.set_event_status(db.query_events()[0]['id'], 'false_alarm')
    vid = db.insert_video('其他片.mp4', duration=40, status='done')
    seen = {}
    monkeypatch.setattr(viz, 'dashboard_png_base64', lambda s: seen.update(s) or '')
    html = build_html(db, tmp_path, video_id=vid)
    assert '其他片.mp4' in html and '东门.mp4' not in html
    assert seen['events'] == seen['pending'] == seen['false_alarm'] == 0
    assert not seen['by_type'] and not seen['by_site'] and not seen['by_severity']
    assert seen['false_alarm_rate'] is None and '>—</div>' in html
    assert '100.0%' not in html and '0.0%' not in html


def test_html_status_filter_with_no_match(db, tmp_path, monkeypatch):
    from zhunxun import viz
    seen = {}
    monkeypatch.setattr(viz, 'dashboard_png_base64', lambda s: seen.update(s) or '')
    html = build_html(db, tmp_path, status='confirmed', severity='low')
    assert seen['events'] == 0 and seen['false_alarm_rate'] is None
    assert '当前筛选范围内没有告警' in html and '已确认' in html
    assert '低等级' in html and '<td' not in html


def test_html_excludes_false_alarms_before_counting(db, tmp_path, monkeypatch):
    from zhunxun import viz
    aa, bb, cc = db.query_events()
    db.set_event_status(aa['id'], 'false_alarm')
    db.set_event_status(bb['id'], 'confirmed')
    seen = {}
    monkeypatch.setattr(viz, 'dashboard_png_base64', lambda s: seen.update(s) or '')
    html = build_html(db, tmp_path, include_false_alarm=False)
    assert html.count("<td class='ev'>") == seen['events'] == 2
    assert seen['confirmed'] == seen['pending'] == 1
    assert seen['false_alarm_rate'] == 0 and '>0.0%</div>' in html
    assert seen['by_severity'] == {'high': 1, 'medium': 1}
    assert seen['by_type'][0]['n'] == seen['by_site'][0]['n'] == 2
    assert f"<td>#{cc['id']}</td>" in html


@pytest.mark.parametrize('payload', [b'', b'not a jpeg'])
def test_html_ignores_bad_evidence(db, tmp_path, payload):
    rel = db.list_evidence(db.query_events()[0]['id'])[0]['thumb_path']
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    html = build_html(db, tmp_path)
    assert html.count('无证据图') == 3
    assert '>—</div>' in html and '0.0%' not in html


def test_export_to_unwritable_path_raises(db, tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    with pytest.raises(ExportError):
        export_csv(db, blocker / "a.csv")


def test_export_buttons_follow_all_three_filters(db, tmp_path, monkeypatch, qtbot):
    """从实际界面按钮路径写文件，避免只测试查询层而漏掉参数传递。"""
    from types import SimpleNamespace
    from zhunxun.ui import view_events
    from zhunxun import viz
    rows = db.query_events()
    db.set_event_status(rows[0]['id'], 'confirmed')
    ctx = SimpleNamespace(db=db, config={'export': {}}, data_dir=tmp_path,
                          session=SimpleNamespace(username='operator'))
    view = view_events.EventListView(ctx)
    qtbot.addWidget(view)
    view.filter_video(rows[0]['video_id'])
    view.status_combo.setCurrentIndex(view.status_combo.findData('pending'))
    view.sev_combo.setCurrentIndex(view.sev_combo.findData('high'))
    assert view.table.rowCount() == 1 and view._ids == [rows[1]['id']]
    csv_file, html_file = tmp_path / '筛选.csv', tmp_path / '筛选.html'
    destinations = iter([csv_file, html_file])
    monkeypatch.setattr(view, '_export_dir', lambda: str(tmp_path))
    monkeypatch.setattr(view_events.QFileDialog, 'getSaveFileName',
                        lambda *args: (str(next(destinations)), ''))
    monkeypatch.setattr(view, '_run_export', lambda func, *args: func())
    timelines = []
    monkeypatch.setattr(viz, 'timeline_png_base64',
                        lambda events, *args: timelines.extend(e['id'] for e in events) or '')
    view.csv_btn.click()
    view.html_btn.click()
    with csv_file.open(encoding='utf-8-sig', newline='') as f:
        assert [int(e['事件ID']) for e in csv.DictReader(f)] == view._ids == timelines
    html = html_file.read_text(encoding='utf-8')
    assert html.count("<td class='ev'>") == 1 and '>—</div>' in html
    assert f"<td>#{rows[1]['id']}</td>" in html


def test_export_video_filter_separates_two_sites(db, tmp_path, monkeypatch):
    from zhunxun import viz
    site = db.insert_site('第二个点位')
    vid = db.insert_video('乙.mp4', duration=20, site_id=site, status='done')
    eid = db.insert_event(vid, db.list_rules()[0]['id'], 0, 10, 10, 'medium', 0.8)
    db.set_event_status(eid, 'false_alarm')
    seen = {}
    monkeypatch.setattr(viz, 'dashboard_png_base64', lambda s: seen.update(s) or '')
    html = build_html(db, tmp_path, video_id=vid)
    assert '东门.mp4' not in html and '乙.mp4' in html and '>100.0%</div>' in html
    assert seen['by_site'] == [{'name': '第二个点位', 'n': 1}]
    assert seen['pending'] == 0 and seen['false_alarm'] == seen['events'] == 1
    path = export_csv(db, tmp_path / '乙.csv', video_id=vid, severity='high')
    assert len(path.read_text(encoding='utf-8-sig').splitlines()) == 1


def test_export_handles_unusable_default_folder(db, tmp_path, qtbot):
    from types import SimpleNamespace
    from zhunxun.ui.view_events import EventListView
    from pathlib import Path
    blocked = tmp_path / 'not_directory'
    blocked.write_text('taken', encoding='utf-8')
    view = EventListView(SimpleNamespace(db=db, config={'export': {'out_dir': str(blocked)}}))
    qtbot.addWidget(view)
    assert view._export_dir() == str(Path.home())


def test_sample_then_normal_restores_settings(qtbot, tmp_path, project_root):
    """样例只用演示规则，正常视频恢复先前设置，分析中不能换源。"""
    from types import SimpleNamespace
    from PySide6.QtCore import Qt
    from zhunxun.app import _seed_rules
    from zhunxun.config import load_config
    from zhunxun.ui.view_tasks import DEMO_RULE, ImportView

    with Database(tmp_path / "video.db") as store:
        _seed_rules(store, project_root / "zhunxun/resources")
        view = ImportView(SimpleNamespace(db=store, config=load_config(), is_admin=True))
        qtbot.addWidget(view)
        assert [r["name"] for r in view._selected_rules()] == ["消防通道占用", "闭馆后人员滞留"]
        view.rule_list.item(1).setCheckState(Qt.Unchecked)
        view.gap_spin.setValue(3.5)
        view.tile_check.setChecked(True)
        view.use_sample()
        view.use_sample()
        assert [r["name"] for r in view._selected_rules()] == [DEMO_RULE]
        assert view.gap_spin.value() == 1 and not view.background_check.isChecked()
        assert not view.tile_check.isChecked()
        view.worker = object()
        view._set_busy(True)
        assert not view.gap_spin.isEnabled() and not view.load_video("blocked.mp4")
        view.worker = None
        view._set_busy(False)
        assert view.load_video(str(project_root / "zhunxun/data/samples/vtest.avi"))
        assert [r["name"] for r in view._selected_rules()] == ["消防通道占用"]
        assert view.gap_spin.value() == 3.5 and view.background_check.isChecked()
        assert view.tile_check.isChecked()


@pytest.fixture
def demo_window(qtbot, db, tmp_path, project_root):
    from types import SimpleNamespace
    from zhunxun.ui.common import AppContext
    from zhunxun.config import load_config
    from zhunxun.ui.main_window import MainWindow
    session = SimpleNamespace(username='demo', user_id=None, role='operator', is_admin=lambda: False)
    ctx = AppContext(db, tmp_path / 'unused.db', load_config(), None, session,
                     tmp_path, project_root / 'zhunxun/resources')
    window = MainWindow(ctx)
    qtbot.addWidget(window)
    return window


def test_finished_video_resets_filters_and_navigates(demo_window, db):
    win = demo_window
    v = win.events
    v.filter_video(1)
    v.status_combo.setCurrentIndex(v.status_combo.findData('confirmed'))
    v.sev_combo.setCurrentIndex(v.sev_combo.findData('low'))
    win.goto(win.importer)
    vid = db.insert_video('B.mp4', status='done', duration=80)
    event = db.insert_event(vid, 1, 0, 9, 9, 'high', 0.8)
    win.importer.processing_finished.emit(vid)
    assert win.stack.currentWidget() is v
    assert v._ids == [event] and v._filters() == dict(video_id=vid, status=None, severity=None)
    v.status_combo.setCurrentIndex(v.status_combo.findData('confirmed'))
    v.refresh()
    assert not v._ids
    win.tasks.open_events.emit(vid)
    assert v._ids == [event]


@pytest.mark.parametrize('status', ['cancelled', 'failed'])
def test_unsuccessful_task_does_not_jump(demo_window, db, status):
    win = demo_window
    win.goto(win.importer)
    vid = db.insert_video('failed.mp4', status=status)
    win.importer.processing_finished.emit(vid)
    assert win.stack.currentWidget() is win.importer
    assert '分析完成' not in win.statusBar().currentMessage()


def test_admin_restore_waits_for_idle_and_requests_relogin(qtbot, tmp_path, project_root, monkeypatch):
    """管理员在新建测试库中恢复真实快照：忙时禁用，成功后保留安全副本并退出。"""
    from types import SimpleNamespace
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from zhunxun.ui.common import AppContext
    from zhunxun.ui.main_window import MainWindow
    from zhunxun.config import load_config
    from zhunxun.auth import AuthManager

    with Database(tmp_path / 'live.db') as store:
        AuthManager(store)
        session = SimpleNamespace(username='test', user_id=1, role='admin', is_admin=lambda: True)
        auth = SimpleNamespace(list_users=lambda token: [], require_admin=lambda *a, **kw: None)
        ctx = AppContext(store, tmp_path / 'live.db', load_config(), auth, session,
                         tmp_path, project_root / 'zhunxun/resources')
        win = MainWindow(ctx)
        qtbot.addWidget(win)
        store.set_setting('phase', 'before')
        snapshot = store.backup(tmp_path / '可恢复.db')
        store.set_setting('phase', 'current')
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(snapshot), ''))
        monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.Yes)
        monkeypatch.setattr(QMessageBox, 'information', lambda *a: None)
        monkeypatch.setattr(QMessageBox, 'critical', lambda *a: pytest.fail(str(a[-1])))
        win.importer.busy_changed.emit(True)
        assert not win.users.restore_btn.isEnabled() and not win.tasks.delete_btn.isEnabled()
        win.users.restore()
        assert store.get_setting('phase') == 'current'
        win.importer.busy_changed.emit(False)
        with qtbot.waitSignal(win.logout_requested, timeout=2000):
            win.users.restore()
        assert store.get_setting('phase') == 'before'
        backup, = (tmp_path / 'backups').glob('before_restore_*.db')
        with Database(backup) as safety:
            assert safety.get_setting('phase') == 'current'


def test_deleted_video_invalidates_detail(demo_window, db):
    win = demo_window
    win._show_event(1, [1, 2, 3])
    assert win.detail.confirm_btn.isEnabled()
    db.delete_video(1)
    win.tasks.video_deleted.emit(1)
    assert win.detail.event_id is None and not win.detail.confirm_btn.isEnabled()
    assert win.detail.scrubber.cap is None and win.detail._video_path is None
    assert not win.detail.false_btn.isEnabled() and not win.detail.next_btn.isEnabled()
    assert win.events.table.rowCount() == 0
    n = db.count('audit_logs')
    win.detail._review('false_alarm')
    assert n == db.count('audit_logs')


def test_stale_review_rejected_without_audit(demo_window, db, monkeypatch):
    from zhunxun.storage import StorageError
    from PySide6.QtWidgets import QMessageBox
    win = demo_window
    win._show_event(1, [1, 2])
    db.delete_video(1)
    n = db.count('audit_logs')
    with pytest.raises(StorageError):
        db.set_event_status(1, 'confirmed')
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: None)
    win.detail._review('confirmed')
    assert win.detail.event_id is None and win.stack.currentWidget() is win.events
    assert db.count('audit_logs') == n


def test_worker_startup_failure_marks_failed(tmp_path, qtbot):
    """在模型初始化前出错也要回写任务状态，不能永久显示等待中。"""
    from zhunxun.config import load_config
    from zhunxun.ui.worker import VideoProcessWorker

    path = tmp_path / "worker.db"
    with Database(path) as store:
        vid = store.insert_video("input.mp4", status="pending")
        worker = VideoProcessWorker(db_path=path, config=load_config(), rules=[], video_path="input.mp4",
                                    video_id=vid, empty_reference="invalid-image!")
        with qtbot.waitSignal(worker.failed, timeout=5000):
            worker.start()
        assert worker.wait(5000)
        assert store.get_video(vid)["status"] == "failed"
