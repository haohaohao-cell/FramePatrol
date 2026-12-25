"""事件列表、事件详情（证据 + 关键帧 + 原视频回放 + 人工复核）。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..ai_core.detector import KEEP_CLASSES
from ..exporter import ExportError, default_export_name, export_csv, export_html
from ..storage import StorageError
from .common import (
    EVENT_STATUS_COLOR,
    EVENT_STATUS_TEXT,
    EVENT_TYPE_TEXT,
    SEVERITY_COLOR,
    SEVERITY_TEXT,
    AppContext,
    ImageLabel,
    bgr_to_pixmap,
    fmt_duration,
    fmt_ts,
    make_table,
    page_title,
    selected_key,
    set_row,
)
from .dialogs import CLASS_TEXT


def event_type_label(event) -> str:
    """事件类型的显示文字，如“消防通道占用 · 行李箱”；类别未知的物体显示“疑似物品占用”。"""
    kind = EVENT_TYPE_TEXT.get(event["event_type"], event["event_type"] or "-")
    name = event["object_name"]
    if name == "unknown_object":
        return "疑似物品占用"
    if name and name != "person":
        class_id = next((key for key, value in KEEP_CLASSES.items() if value == name), None)
        return f"{kind} · {CLASS_TEXT.get(class_id, name)}"
    return kind


class EventListView(QWidget):
    """事件列表页：按视频、复核状态、等级筛选；双击进入详情；导出 CSV、一键生成 HTML 巡检报告。"""
    open_event = Signal(int, list)  # event_id, 当前列表全部 id（详情页上一条/下一条）

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)

        header = QHBoxLayout()
        header.addWidget(page_title("事件列表", "双击查看证据与原视频，完成人工复核"))
        header.addStretch()
        self.csv_btn = QPushButton("导出 CSV")
        self.csv_btn.setProperty("kind", "ghost")
        self.html_btn = QPushButton("生成巡检报告")
        self.csv_btn.clicked.connect(self.export_csv)
        self.html_btn.clicked.connect(self.export_html)
        header.addWidget(self.csv_btn)
        header.addWidget(self.html_btn)
        layout.addLayout(header)

        filters = QHBoxLayout()
        self.video_combo = QComboBox()
        self.status_combo = QComboBox()
        self.status_combo.addItem("全部状态", None)
        for k, v in EVENT_STATUS_TEXT.items():
            self.status_combo.addItem(v, k)
        self.sev_combo = QComboBox()
        self.sev_combo.addItem("全部等级", None)
        for k, v in SEVERITY_TEXT.items():
            self.sev_combo.addItem(v, k)
        for label, combo in (("视频", self.video_combo), ("状态", self.status_combo),
                             ("等级", self.sev_combo)):
            filters.addWidget(QLabel(label))
            filters.addWidget(combo)
            combo.currentIndexChanged.connect(self._reload)
        filters.addStretch()
        self.count_label = QLabel()
        self.count_label.setStyleSheet("color:#7f8c8d;")
        filters.addWidget(self.count_label)
        layout.addLayout(filters)

        self.table = make_table(["ID", "视频", "点位", "规则", "类型", "开始", "结束", "持续",
                                 "等级", "置信度", "复核状态"], stretch_col=3)
        self.table.doubleClicked.connect(self._open)
        layout.addWidget(self.table)
        self._ids: list[int] = []
        self.refresh()

    def refresh(self) -> None:
        """重新加载筛选下拉框和事件列表。"""
        current = self.video_combo.currentData()
        self.video_combo.blockSignals(True)
        self.video_combo.clear()
        self.video_combo.addItem("全部视频", None)
        for v in self.ctx.db.list_videos():
            self.video_combo.addItem(f"#{v['id']} {Path(v['path']).name}", v["id"])
        self.video_combo.setCurrentIndex(max(0, self.video_combo.findData(current)))
        self.video_combo.blockSignals(False)
        self._reload()

    def filter_video(self, video_id: int) -> None:
        """显式查看任务时先清掉上一任务的状态、等级筛选；普通刷新不清空。"""
        for combo in (self.status_combo, self.sev_combo):
            prev = combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(prev)
        self.refresh()
        self.video_combo.setCurrentIndex(max(0, self.video_combo.findData(video_id)))

    def _filters(self) -> dict:
        """列表和两种导出共享视频、复核状态及等级三个条件。"""
        return dict(video_id=self.video_combo.currentData(),
                    status=self.status_combo.currentData(),
                    severity=self.sev_combo.currentData())

    def _reload(self) -> None:
        rows = self.ctx.db.query_events(**self._filters())
        self._ids = [int(r["id"]) for r in rows]
        self.table.setRowCount(len(rows))
        for i, e in enumerate(rows):
            sev, st = e["severity"] or "", e["status"] or "pending"
            set_row(self.table, i, [
                e["id"], f"#{e['video_id']} {Path(e['video_path'] or '').name}",
                e["site_name"] or "-", e["rule_name"] or "-",
                event_type_label(e),
                fmt_ts(e["start_ts"]), fmt_ts(e["end_ts"]), f"{e['duration'] or 0:.1f}s",
                SEVERITY_TEXT.get(sev, sev),
                "—" if e["object_name"] == "unknown_object" else f"{e['conf_avg'] or 0:.2f}",
                EVENT_STATUS_TEXT.get(st, st),
            ], colors={8: SEVERITY_COLOR.get(sev, "#2c3e50"),
                       10: EVENT_STATUS_COLOR.get(st, "#2c3e50")}, key=e["id"])
        self.count_label.setText(f"共 {len(rows)} 条")

    def _open(self) -> None:
        eid = selected_key(self.table)
        if eid is not None:
            self.open_event.emit(int(eid), list(self._ids))

    # ------------------------------------------------------------ 导出
    def _export_dir(self) -> str:
        from ..config import DATA_ROOT, resolve_path
        out = resolve_path(self.ctx.config["export"]["out_dir"], DATA_ROOT)
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError:
            # 默认目录不可用时仍允许用户在保存对话框中选择其他位置。
            return str(Path.home())
        return str(out)

    def export_csv(self) -> None:
        """按当前筛选条件导出事件明细 CSV。"""
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 CSV", os.path.join(self._export_dir(), default_export_name("事件", "csv")),
            "CSV (*.csv)")
        if not path:
            return
        filters = self._filters()
        self._run_export(lambda: export_csv(self.ctx.db, path, **filters), path, "csv")

    def export_html(self) -> None:
        """按当前筛选条件生成单文件 HTML 巡检报告。"""
        path, _ = QFileDialog.getSaveFileName(
            self, "生成巡检报告",
            os.path.join(self._export_dir(), default_export_name("巡检报告", "html")),
            "HTML (*.html)")
        if not path:
            return
        title = self.ctx.config["export"].get("report_title", "巡检报告")
        filters = self._filters()
        self._run_export(lambda: export_html(
            self.ctx.db, self.ctx.data_dir, path, title=title,
            operator=self.ctx.session.username, **filters), path, "html")

    def _run_export(self, func, path: str, kind: str) -> None:
        from PySide6.QtWidgets import QApplication
        while True:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                func()
                break
            except ExportError as exc:
                QApplication.restoreOverrideCursor()
                if QMessageBox.warning(self, "导出失败", f"{exc}\n\n关闭占用该文件的程序后可重试。",
                                       QMessageBox.Retry | QMessageBox.Cancel
                                       ) != QMessageBox.Retry:
                    return
                continue
            finally:
                if QApplication.overrideCursor() is not None:
                    QApplication.restoreOverrideCursor()
        self.ctx.db.add_audit(f"export_{kind}", user_id=self.ctx.session.user_id, target=path)
        if QMessageBox.information(self, "导出完成", f"已保存到：\n{path}\n\n现在打开吗？",
                                   QMessageBox.Open | QMessageBox.Close) == QMessageBox.Open:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class VideoScrubber(QWidget):
    """原视频回放：拖动跳转、播放/暂停，叠加规则区域与事件时间段。"""

    def __init__(self) -> None:
        super().__init__()
        self.cap: cv2.VideoCapture | None = None
        self.fps = 25.0
        self.frames = 0
        self.polygon: list[list[float]] = []
        self.segment = (0.0, 0.0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.image = ImageLabel("原视频不可用")
        layout.addWidget(self.image, 1)
        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("播放")
        self.play_btn.setFixedWidth(90)
        self.play_btn.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._seek)
        self.time_label = QLabel("00:00.0")
        self.time_label.setFixedWidth(130)
        back_btn = QPushButton("-2s")
        fwd_btn = QPushButton("+2s")
        for b, delta in ((back_btn, -2.0), (fwd_btn, 2.0)):
            b.setProperty("kind", "ghost")
            b.setFixedWidth(60)
            b.clicked.connect(lambda _=False, d=delta: self.jump(self.current_ts() + d))
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(back_btn)
        ctrl.addWidget(self.slider, 1)
        ctrl.addWidget(fwd_btn)
        ctrl.addWidget(self.time_label)
        layout.addLayout(ctrl)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    def load(self, path: str | None, polygon: list[list[float]], segment: tuple[float, float]) -> bool:
        """打开视频准备回放，并跳到事件开始处。

        Args:
            path: 视频文件路径。
            polygon: 规则区域，播放时叠加显示（事件进行中变红）。
            segment: 事件的 (开始, 结束) 秒数。

        Returns:
            视频能否打开。
        """
        self.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.polygon, self.segment = polygon, segment
        if not path or not Path(path).exists():
            self.image.set_pixmap(None)
            self.slider.setEnabled(False)
            return False
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.image.set_pixmap(None)
            return False
        self.cap = cap
        raw = cap.get(cv2.CAP_PROP_FPS) or 0
        self.fps = raw if 0 < raw <= 240 else 25.0
        self.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.slider.setEnabled(True)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.frames - 1))
        self.slider.blockSignals(False)
        return True

    def current_ts(self) -> float:
        """当前播放位置（秒）。"""
        return self.slider.value() / self.fps

    def jump(self, ts: float) -> None:
        """跳到指定时间（秒）并显示该帧。"""
        if self.cap is None:
            return
        self.slider.setValue(int(max(0.0, ts) * self.fps))
        self._seek(self.slider.value())

    def frame_at(self, ts: float) -> np.ndarray | None:
        """读取指定时间的一帧（用于事件前后关键帧），读不到返回 None。"""
        if self.cap is None:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0.0, ts) * self.fps))
        ok, frame = self.cap.read()
        return self._annotate(frame, ts) if ok else None

    def _seek(self, frame_no: int) -> None:
        if self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        self._show_next(frame_no)

    def _show_next(self, frame_no: int) -> None:
        ok, frame = self.cap.read()
        if not ok:
            self.stop()
            return
        ts = frame_no / self.fps
        self.image.set_pixmap(bgr_to_pixmap(self._annotate(frame, ts)))
        start, end = self.segment
        mark = "  [事件进行中]" if start <= ts <= end else ""
        self.time_label.setText(f"{fmt_ts(ts)}{mark}")

    def _annotate(self, frame: np.ndarray, ts: float) -> np.ndarray:
        h, w = frame.shape[:2]
        if self.polygon:
            pts = np.array([[int(x * w), int(y * h)] for x, y in self.polygon], np.int32)
            start, end = self.segment
            color = (60, 60, 230) if start <= ts <= end else (80, 200, 80)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
            cv2.polylines(frame, [pts], True, color, 2)
        return frame

    def toggle(self) -> None:
        """播放 / 暂停。"""
        if self.timer.isActive():
            self.stop()
        elif self.cap is not None:
            self.timer.start(int(1000 / min(self.fps, 25)))
            self.play_btn.setText("暂停")

    def stop(self) -> None:
        """暂停播放。"""
        self.timer.stop()
        self.play_btn.setText("播放")

    def _tick(self) -> None:
        step = max(1, int(round(self.fps / 25)))
        nxt = self.slider.value() + step
        if nxt >= self.frames:
            self.stop()
            return
        self.slider.blockSignals(True)
        self.slider.setValue(nxt)
        self.slider.blockSignals(False)
        if step > 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, nxt)
        self._show_next(nxt)

    def release(self) -> None:
        """释放视频文件句柄（离开详情页时调用）。"""
        self.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class EventDetailView(QWidget):
    """事件详情页：证据图、事件前后 5 张关键帧、原视频回放、事件信息，以及确认/误报/撤销复核。"""
    status_changed = Signal(int)
    back_requested = Signal()

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.event_id: int | None = None
        self.siblings: list[int] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        header = QHBoxLayout()
        back = QPushButton("← 返回列表")
        back.setProperty("kind", "ghost")
        back.clicked.connect(self.back_requested.emit)
        self.title = page_title("事件详情", "从事件列表双击一条事件")
        self.prev_btn = QPushButton("上一条")
        self.next_btn = QPushButton("下一条")
        for b in (self.prev_btn, self.next_btn):
            b.setProperty("kind", "ghost")
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        self.next_btn.clicked.connect(lambda: self._step(1))
        header.addWidget(back)
        header.addSpacing(12)
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.prev_btn)
        header.addWidget(self.next_btn)
        root.addLayout(header)

        body = QHBoxLayout()
        # 左：证据与回放
        left = QVBoxLayout()
        tabs_row = QHBoxLayout()
        self.evidence_btn = QPushButton("证据帧")
        self.video_btn = QPushButton("原视频回放")
        for b in (self.evidence_btn, self.video_btn):
            b.setCheckable(True)
            b.setProperty("kind", "ghost")
            tabs_row.addWidget(b)
        tabs_row.addStretch()
        self.open_file_btn = QPushButton("用系统播放器打开")
        self.open_file_btn.setProperty("kind", "ghost")
        self.open_file_btn.clicked.connect(self._open_external)
        tabs_row.addWidget(self.open_file_btn)
        left.addLayout(tabs_row)
        self.evidence = ImageLabel("该事件没有证据图")
        self.scrubber = VideoScrubber()
        left.addWidget(self.evidence, 1)
        left.addWidget(self.scrubber, 1)
        self.evidence_btn.clicked.connect(lambda: self._show_tab(0))
        self.video_btn.clicked.connect(lambda: self._show_tab(1))

        strip_title = QLabel("关键帧：事件前 2 秒 / 开始 / 中段 / 结束 / 结束后 2 秒（点击跳转回放）")
        strip_title.setStyleSheet("color:#7f8c8d;")
        left.addWidget(strip_title)
        strip = QHBoxLayout()
        self.keyframes: list[tuple[ImageLabel, QLabel]] = []
        for _ in range(5):
            box = QVBoxLayout()
            img = ImageLabel("-")
            img.setMinimumSize(120, 75)
            img.setMaximumHeight(110)
            cap = QLabel("")
            cap.setAlignment(Qt.AlignCenter)
            cap.setStyleSheet("color:#7f8c8d;font-size:11px;")
            box.addWidget(img)
            box.addWidget(cap)
            strip.addLayout(box)
            self.keyframes.append((img, cap))
        left.addLayout(strip)
        body.addLayout(left, 3)

        # 右：信息与复核
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(330)
        pl = QVBoxLayout(panel)
        self.status_badge = QLabel()
        self.status_badge.setAlignment(Qt.AlignCenter)
        pl.addWidget(self.status_badge)
        self.form = QFormLayout()
        self.fields: dict[str, QLabel] = {}
        for key, label in (("rule", "触发规则"), ("type", "事件类型"), ("severity", "严重等级"),
                           ("time", "起止时间"), ("duration", "持续时长"), ("conf", "平均置信度"),
                           ("video", "所属视频"), ("site", "点位"), ("evidence", "证据帧")):
            value = QLabel("-")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.fields[key] = value
            self.form.addRow(f"<b>{label}</b>", value)
        pl.addLayout(self.form)
        pl.addStretch()
        pl.addWidget(QLabel("<b>人工复核</b>"))
        grid = QGridLayout()
        self.confirm_btn = QPushButton("确认告警")
        self.confirm_btn.setProperty("kind", "success")
        self.false_btn = QPushButton("标记误报")
        self.false_btn.setProperty("kind", "danger")
        self.reset_btn = QPushButton("撤销复核")
        self.reset_btn.setProperty("kind", "ghost")
        grid.addWidget(self.confirm_btn, 0, 0)
        grid.addWidget(self.false_btn, 0, 1)
        grid.addWidget(self.reset_btn, 1, 0, 1, 2)
        pl.addLayout(grid)
        hint = QLabel("复核结果写入审计日志，并计入统计页误报率。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#95a5a6;font-size:11px;")
        pl.addWidget(hint)
        self.confirm_btn.clicked.connect(lambda: self._review("confirmed"))
        self.false_btn.clicked.connect(lambda: self._review("false_alarm"))
        self.reset_btn.clicked.connect(lambda: self._review("pending"))
        body.addWidget(panel)
        root.addLayout(body, 1)

        self._video_path: str | None = None
        self._show_tab(0)
        self._set_enabled(False)

    def _set_enabled(self, on: bool) -> None:
        for b in (self.confirm_btn, self.false_btn, self.reset_btn, self.prev_btn,
                  self.next_btn, self.open_file_btn, self.video_btn):
            b.setEnabled(on)

    def _show_tab(self, idx: int) -> None:
        self.evidence.setVisible(idx == 0)
        self.scrubber.setVisible(idx == 1)
        self.evidence_btn.setChecked(idx == 0)
        self.video_btn.setChecked(idx == 1)
        if idx == 0:
            self.scrubber.stop()

    def clear_event(self) -> None:
        """撤下失效详情，停止回放，同时禁用复核、跳转和外部打开。"""
        self.event_id = None
        self.siblings = []
        self._video_path = None
        self.scrubber.release()
        self.scrubber.image.set_pixmap(None)
        self.scrubber.slider.setRange(0, 0)
        self.scrubber.time_label.clear()
        self._show_tab(0)
        self._set_enabled(False)
        self.evidence.set_pixmap(None)
        self.title.setText('事件详情 · 请从列表重新选择')
        self.status_badge.clear()
        for field in self.fields.values():
            field.setText('-')
        for image, caption in self.keyframes:
            image.set_pixmap(None)
            image.setEnabled(False)
            caption.clear()

    def load(self, event_id: int, siblings: list[int] | None = None) -> None:
        """显示一条事件。

        Args:
            event_id: 事件 ID。
            siblings: 列表页当前的全部事件 ID，用于“上一条 / 下一条”和复核后自动跳到下一条。
        """
        if siblings is not None:
            self.siblings = siblings
        e = self.ctx.db.get_event_detail(event_id)
        if e is None:
            self.clear_event()
            return
        self.event_id = event_id
        self._set_enabled(True)
        self.title.setText(f"<span style='font-size:22px;font-weight:bold;color:#2c3e50'>"
                           f"事件 #{event_id}</span><br><span style='color:#7f8c8d'>"
                           f"{e['rule_name'] or '未知规则'}</span>")
        sev = e["severity"] or ""
        self.fields["rule"].setText(e["rule_name"] or "-")
        self.fields["type"].setText(event_type_label(e))
        self.fields["severity"].setText(
            f"<span style='color:{SEVERITY_COLOR.get(sev, '#2c3e50')};font-weight:bold'>"
            f"{SEVERITY_TEXT.get(sev, sev)}</span>")
        self.fields["time"].setText(f"{fmt_ts(e['start_ts'])} → {fmt_ts(e['end_ts'])}")
        self.fields["duration"].setText(fmt_duration(e["duration"]))
        self.fields["conf"].setText(
            "—" if e["object_name"] == "unknown_object" else f"{e['conf_avg'] or 0:.3f}")
        self.fields["video"].setText(f"#{e['video_id']} {Path(e['video_path'] or '').name}")
        self.fields["video"].setToolTip(e["video_path"] or "")
        self.fields["site"].setText(e["site_name"] or "未分配")
        self._update_badge(e["status"])

        evidence = self.ctx.db.list_evidence(event_id)
        if evidence:
            ev = evidence[0]
            self.evidence.set_path(self.ctx.resolve_data_path(ev["thumb_path"]))
            self.fields["evidence"].setText(
                f"第 {ev['frame_no']} 帧 · {fmt_ts(ev['ts'])} · conf {ev['conf'] or 0:.2f}")
        else:
            self.evidence.set_path(None)
            self.fields["evidence"].setText("无")

        polygon = json.loads(e["polygon"]) if e["polygon"] else []
        start, end = float(e["start_ts"] or 0), float(e["end_ts"] or 0)
        self._video_path = e["video_path"]
        ok = self.scrubber.load(e["video_path"], polygon, (start, end))
        self.video_btn.setEnabled(ok)
        self.open_file_btn.setEnabled(ok)
        points = [start - 2, start, (start + end) / 2, end, end + 2]
        names = ["前 2 秒", "开始", "中段", "结束", "后 2 秒"]
        for (img, cap), ts, name in zip(self.keyframes, points, names):
            img.setEnabled(ok)
            frame = self.scrubber.frame_at(ts) if ok else None
            img.set_pixmap(bgr_to_pixmap(frame) if frame is not None else None)
            cap.setText(f"{name} {fmt_ts(max(ts, 0))}")
            img.mousePressEvent = (lambda _ev, t=ts: (self._show_tab(1), self.scrubber.jump(t)))
        if ok:
            self.scrubber.jump(start)
        idx = self.siblings.index(event_id) if event_id in self.siblings else -1
        self.prev_btn.setEnabled(idx > 0)
        self.next_btn.setEnabled(0 <= idx < len(self.siblings) - 1)

    def _update_badge(self, status: str) -> None:
        color = EVENT_STATUS_COLOR.get(status, "#7f8c8d")
        self.status_badge.setText(EVENT_STATUS_TEXT.get(status, status))
        self.status_badge.setStyleSheet(
            f"background:{color};color:white;font-size:16px;font-weight:bold;"
            "padding:8px;border-radius:4px;")

    def _review(self, status: str) -> None:
        if self.event_id is None:
            return
        try:
            self.ctx.db.set_event_status(self.event_id, status, user_id=self.ctx.session.user_id)
        except StorageError as exc:
            self.clear_event()
            QMessageBox.warning(self, '无法复核', str(exc))
            self.back_requested.emit()
            return
        self._update_badge(status)
        self.status_changed.emit(self.event_id)
        # 复核后自动跳到下一条待复核，提高值班效率
        if status != "pending":
            idx = self.siblings.index(self.event_id) if self.event_id in self.siblings else -1
            for nxt in self.siblings[idx + 1:]:
                row = self.ctx.db.get_event(nxt)
                if row is not None and row["status"] == "pending":
                    self.load(nxt)
                    return

    def _step(self, delta: int) -> None:
        if self.event_id in self.siblings:
            idx = self.siblings.index(self.event_id) + delta
            if 0 <= idx < len(self.siblings):
                self.load(self.siblings[idx])

    def _open_external(self) -> None:
        if self._video_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._video_path))

    def hideEvent(self, event) -> None:  # noqa: N802
        """离开页面时暂停回放。"""
        self.scrubber.stop()
        super().hideEvent(event)
