"""视频任务列表 + 导入处理视图。"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..auth import AuthError
from ..config import PACKAGE_ROOT
from .common import (
    EVENT_TYPE_TEXT,
    VIDEO_STATUS_TEXT,
    AppContext,
    bgr_to_pixmap,
    fmt_duration,
    make_table,
    page_title,
    read_first_frame,
    selected_key,
    set_row,
)
from .roi_canvas import RoiCanvas
from .worker import VideoProcessWorker

DEMO_RULE = "示例-左侧通道占用"
OVERLAY_COLORS = ["#e74c3c", "#f39c12", "#9b59b6", "#1abc9c", "#3498db"]
STATUS_COLOR = {"done": "#27ae60", "failed": "#e74c3c", "processing": "#3498db",
                "cancelled": "#95a5a6", "pending": "#f39c12"}


class VideoListView(QWidget):
    """已导入视频；可查看事件、删除。"""

    open_events = Signal(int)
    video_deleted = Signal(int)

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        header = QHBoxLayout()
        header.addWidget(page_title("视频任务", "所有导入过的巡检视频及处理结果"))
        header.addStretch()
        self.events_btn = QPushButton("查看事件")
        self.delete_btn = QPushButton("删除")
        self.delete_btn.setProperty("kind", "danger")
        refresh = QPushButton("刷新")
        refresh.setProperty("kind", "ghost")
        for b in (self.events_btn, self.delete_btn, refresh):
            header.addWidget(b)
        layout.addLayout(header)

        self.table = make_table(["ID", "文件", "点位", "分辨率", "时长", "状态", "进度", "事件数",
                                 "导入时间"], stretch_col=1)
        self.table.doubleClicked.connect(self._open_events)
        layout.addWidget(self.table)

        self.events_btn.clicked.connect(self._open_events)
        self.delete_btn.clicked.connect(self._delete)
        refresh.clicked.connect(self.refresh)
        self.delete_btn.setVisible(ctx.is_admin)
        self.refresh()

    def refresh(self) -> None:
        """重新加载视频列表（含状态、进度、事件数）。"""
        rows = self.ctx.db.list_videos()
        self.table.setRowCount(len(rows))
        for i, v in enumerate(rows):
            status = v["status"] or "pending"
            set_row(self.table, i, [
                v["id"], Path(v["path"]).name, v["site_name"] or "-",
                f"{v['width']}×{v['height']}" if v["width"] else "-",
                fmt_duration(v["duration"]), VIDEO_STATUS_TEXT.get(status, status),
                f"{(v['progress'] or 0) * 100:.0f}%", v["event_count"], v["imported_at"] or "",
            ], colors={5: STATUS_COLOR.get(status, "#2c3e50")}, key=v["id"])
            self.table.item(i, 1).setToolTip(v["path"])

    def _open_events(self) -> None:
        vid = selected_key(self.table)
        if vid is not None:
            self.open_events.emit(int(vid))

    def _delete(self) -> None:
        """删除选中的视频记录；权限由 auth 服务层校验，值班员会被拒绝并留审计。"""
        vid = selected_key(self.table)
        if vid is None:
            return
        if not self.delete_btn.isEnabled():
            return
        if QMessageBox.question(self, "删除视频", f"删除视频 #{vid} 及其全部事件记录？"
                                "（原视频文件不会被删除）") != QMessageBox.Yes:
            return
        try:
            self.ctx.auth.delete_video(int(vid), token=self.ctx.token)
        except AuthError as exc:
            QMessageBox.warning(self, "无法删除", f"{exc}\n\n本次操作已写入审计日志。")
            return
        self.refresh()
        self.video_deleted.emit(int(vid))


class ImportView(QWidget):
    """选择视频 → 预览首帧与规则区域 → 后台处理 → 实时进度。"""

    processing_finished = Signal(int)  # video_id
    busy_changed = Signal(bool)
    edit_region_requested = Signal(object, object)  # rule_id, background

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.worker: VideoProcessWorker | None = None
        self.video_path: str | None = None
        self.video_info: dict = {}
        self.current_video_id: int | None = None
        # 首次切到样例前保存普通视频的偏好，重复点样例时不覆盖快照。
        self._before_sample: tuple[dict[int, bool], float, bool, bool] | None = None

        root = QHBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)

        # 左侧：预览
        left = QVBoxLayout()
        left.addWidget(page_title("导入视频", "选择固定机位视频，确认规则区域后开始分析"))
        self.canvas = RoiCanvas(editable=False)
        left.addWidget(self.canvas, 1)
        self.info_label = QLabel("支持 mp4 / avi / mov / mkv")
        self.info_label.setStyleSheet("color:#7f8c8d;")
        left.addWidget(self.info_label)
        root.addLayout(left, 3)

        # 右侧：参数与进度
        right = QVBoxLayout()
        file_box = QGroupBox("1. 视频文件")
        fl = QVBoxLayout(file_box)
        self.file_label = QLabel("未选择")
        self.file_label.setWordWrap(True)
        browse = QPushButton("选择视频…")
        browse.clicked.connect(self.browse)
        sample = QPushButton("使用样例视频")
        sample.setProperty("kind", "ghost")
        sample.clicked.connect(self.use_sample)
        row = QHBoxLayout()
        row.addWidget(browse)
        row.addWidget(sample)
        fl.addWidget(self.file_label)
        fl.addLayout(row)
        right.addWidget(file_box)

        site_box = QGroupBox("2. 点位")
        sl = QHBoxLayout(site_box)
        self.site_combo = QComboBox()
        add_site = QPushButton("新建")
        add_site.setProperty("kind", "ghost")
        add_site.clicked.connect(self.add_site)
        sl.addWidget(self.site_combo, 1)
        sl.addWidget(add_site)
        right.addWidget(site_box)

        reference_box = QGroupBox("空场参考")
        reference_layout = QVBoxLayout(reference_box)
        self.background_check = QCheckBox("比对空场，查找静置物品")
        self.background_check.setChecked(True)
        self.background_check.toggled.connect(self._update_reference)
        reference_layout.addWidget(self.background_check)
        self.reference_label = QLabel()
        self.reference_label.setWordWrap(True)
        reference_layout.addWidget(self.reference_label)
        reference_buttons = QHBoxLayout()
        self.choose_reference_btn = QPushButton("选空场图片")
        self.choose_reference_btn.clicked.connect(self._choose_reference)
        self.clear_reference_btn = QPushButton("改用视频首帧")
        self.clear_reference_btn.clicked.connect(self._clear_reference)
        reference_buttons.addWidget(self.choose_reference_btn)
        reference_buttons.addWidget(self.clear_reference_btn)
        reference_layout.addLayout(reference_buttons)
        # 不比对空场时才有意义：切块扫描小箱子，准但慢（约慢 3 倍）。
        self.tile_check = QCheckBox("精细找小箱子（慢约 3 倍）")
        self.tile_check.setToolTip(
            "不比对空场时，把含“行李箱”的区域切成小块再检测，能找到画面里很小的箱子；"
            "每帧要多跑 4~12 次推理。")
        self.tile_check.setChecked(bool(ctx.config.get("occupancy", {}).get("tile_scan", False)))
        reference_layout.addWidget(self.tile_check)
        right.addWidget(reference_box)
        self.site_combo.currentIndexChanged.connect(self._update_reference)

        rule_box = QGroupBox("3. 监测区域")
        rl = QVBoxLayout(rule_box)
        self.rule_list = QListWidget()
        self.rule_list.itemChanged.connect(self._update_overlays)
        self.rule_list.currentItemChanged.connect(self._update_region_buttons)
        rl.addWidget(self.rule_list)
        hint = QLabel("勾选本次要分析的区域。")
        rl.addWidget(hint)
        self.add_region_btn = QPushButton("新建区域")
        self.add_region_btn.clicked.connect(self._add_region)
        self.edit_region_btn = QPushButton("编辑区域")
        self.edit_region_btn.clicked.connect(self._edit_region)
        self.rule_list.itemDoubleClicked.connect(self._edit_region)
        tools = QHBoxLayout()
        for button in (self.add_region_btn, self.edit_region_btn):
            button.setVisible(ctx.is_admin)
            tools.addWidget(button)
        rl.addLayout(tools)
        form = QFormLayout()
        self.gap_spin = QDoubleSpinBox()
        self.gap_spin.setRange(0.5, 10)
        self.gap_spin.setSingleStep(0.5)
        self.gap_spin.setValue(2.5)
        self._source_controls = (browse, sample, add_site, self.gap_spin)
        self.gap_spin.setSuffix(" 秒")
        self.gap_spin.setToolTip("两次命中的间隔超过该值视为目标已离开")
        form.addRow("离开判定间隔", self.gap_spin)
        rl.addLayout(form)
        right.addWidget(rule_box, 1)

        run_box = QGroupBox("4. 分析")
        pl = QVBoxLayout(run_box)
        buttons = QHBoxLayout()
        self.start_btn = QPushButton("开始分析")
        self.start_btn.setProperty("kind", "success")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setProperty("kind", "danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.cancel_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat("%p%")
        self.status_label = QLabel("就绪")
        self.status_label.setWordWrap(True)
        pl.addLayout(buttons)
        pl.addWidget(self.progress)
        pl.addWidget(self.status_label)
        right.addWidget(run_box)
        root.addLayout(right, 2)

        self.refresh()

    # ------------------------------------------------------------ 数据
    def refresh(self) -> None:
        """重新加载点位和规则列表，保留当前选择。"""
        current = self.site_combo.currentData()
        self.site_combo.clear()
        self.site_combo.addItem("（不指定）", None)
        for s in self.ctx.db.list_sites():
            label = s["name"] + (f" · {s['building']}" if s["building"] else "")
            self.site_combo.addItem(label, s["id"])
        idx = self.site_combo.findData(current)
        self.site_combo.setCurrentIndex(max(idx, 0))

        selection = {}
        for i in range(self.rule_list.count()):
            item = self.rule_list.item(i)
            selection[item.data(Qt.UserRole)] = item.checkState()
        current = self.rule_list.currentItem()
        current_id = current.data(Qt.UserRole) if current is not None else None
        self.rule_list.blockSignals(True)
        self.rule_list.clear()
        for r in self.ctx.db.list_rules():
            type_label = EVENT_TYPE_TEXT.get(r["event_type"], r["event_type"])
            item = QListWidgetItem(f"{r['name']}  ·  {type_label}")
            item.setData(Qt.UserRole, r["id"])
            item.setToolTip(f"{type_label} · 持续 {r['dwell_s']:g} 秒")
            is_demo = r["name"] == DEMO_RULE
            item.setData(Qt.UserRole + 1, is_demo)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            default = Qt.Checked if is_demo == (self._before_sample is not None) else Qt.Unchecked
            if not r["enabled"]:
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
                item.setCheckState(Qt.Unchecked)
            else:
                item.setCheckState(selection.get(r["id"], default))
            self.rule_list.addItem(item)
            if r["id"] == current_id:
                self.rule_list.setCurrentItem(item)
        self.rule_list.blockSignals(False)
        self._update_overlays()
        self._update_region_buttons()
        self._update_reference()

    def _checked_rule_ids(self) -> set[int]:
        out = set()
        for i in range(self.rule_list.count()):
            item = self.rule_list.item(i)
            if item.checkState() == Qt.Checked:
                out.add(int(item.data(Qt.UserRole)))
        return out

    def _selected_rules(self) -> list[dict]:
        ids = self._checked_rule_ids()
        rows = [r for r in self.ctx.db.list_rules() if r["id"] in ids and r["enabled"]]
        return [{
            "db_id": r["id"], "name": r["name"], "event_type": r["event_type"],
            "classes": json.loads(r["classes"]), "polygon": json.loads(r["polygon"]),
            "dwell_s": r["dwell_s"], "conf_thr": r["conf_thr"], "cooldown_s": r["cooldown_s"],
            "severity": r["severity"], "enabled": True,
        } for r in rows]

    def _update_overlays(self, *_args) -> None:
        checked = self._checked_rule_ids()
        overlays = [
            (row["name"], json.loads(row["polygon"]), OVERLAY_COLORS[i % len(OVERLAY_COLORS)],
             row["id"] in checked)
            for i, row in enumerate(self.ctx.db.list_rules())
        ] if self.video_path else []
        self.canvas.set_overlays(overlays)
        self._update_start_enabled()

    def _update_region_buttons(self, *_args) -> None:
        available = self.ctx.is_admin and bool(self.video_path) and self.worker is None
        self.add_region_btn.setEnabled(available)
        self.edit_region_btn.setEnabled(available and self.rule_list.currentItem() is not None)

    def _add_region(self) -> None:
        if self.add_region_btn.isEnabled():
            self.edit_region_requested.emit(None, self.canvas.pixmap())

    def _edit_region(self, *_args) -> None:
        if self.edit_region_btn.isEnabled():
            rule_id = int(self.rule_list.currentItem().data(Qt.UserRole))
            self.edit_region_requested.emit(rule_id, self.canvas.pixmap())

    def _reference_key(self) -> str | None:
        site_id = self.site_combo.currentData()
        if site_id is not None:
            return f"empty_reference.site.{site_id}"
        if self.video_path:
            digest = hashlib.sha256(os.path.normcase(self.video_path).encode()).hexdigest()
            return f"empty_reference.video.{digest}"
        return None

    def _update_reference(self, *_args) -> None:
        key = self._reference_key()
        stored = self.ctx.db.get_setting(key) if key else None
        enabled = self.background_check.isChecked()
        self.reference_label.setText("已保存空场图片" if stored else
                                     "默认使用视频首帧。首帧有占用物时，请选空场图片。")
        self.reference_label.setVisible(enabled)
        self.choose_reference_btn.setEnabled(enabled and key is not None and self.worker is None)
        self.clear_reference_btn.setEnabled(enabled and bool(stored) and self.worker is None)
        # 比对空场时已能发现静置物品，切块扫描只在关闭空场比对时可选。
        self.tile_check.setVisible(not enabled)
        self.tile_check.setEnabled(not enabled and self.worker is None)

    def _choose_reference(self) -> None:
        key = self._reference_key()
        if key is None:
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "选同一机位的空场图片", "", "图片 (*.jpg *.jpeg *.png *.bmp)")
        if not filename:
            return
        try:
            image = cv2.imdecode(np.frombuffer(Path(filename).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法读取图片")
            h, w = image.shape[:2]
            scale = min(1.0, 960 / max(w, h))
            image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
            ok, encoded = cv2.imencode(".jpg", image)
            if not ok:
                raise ValueError("无法保存图片")
            self.ctx.db.set_setting(key, base64.b64encode(encoded.tobytes()).decode("ascii"))
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "空场图片不可用", str(exc))
        self._update_reference()

    def _clear_reference(self) -> None:
        key = self._reference_key()
        if key:
            self.ctx.db.set_setting(key, "")
            self._update_reference()

    def _update_start_enabled(self) -> None:
        self.start_btn.setEnabled(bool(self.video_path) and bool(self._checked_rule_ids())
                                  and self.worker is None)

    # ------------------------------------------------------------ 文件
    def browse(self) -> None:
        """选择本地视频文件（mp4 / avi / mov / mkv）。"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择巡检视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*.*)")
        if path:
            self.load_video(path)

    def use_sample(self) -> None:
        """载入自带样例视频并勾选配套的“示例”规则，用于快速演示。"""
        sample = PACKAGE_ROOT / "data" / "samples" / "vtest.avi"
        if not sample.exists():
            QMessageBox.warning(self, "找不到样例", "data/samples/vtest.avi 不存在。")
            return
        if not any(r["name"] == DEMO_RULE and r["enabled"] for r in self.ctx.db.list_rules()):
            QMessageBox.warning(self, "样例规则不可用", "请管理员在规则配置中启用示例规则，或导入 rules.demo.json。")
            return
        self.load_video(str(sample), sample_mode=True)

    def _switch_preset(self, sample_mode: bool) -> None:
        """独立管理样例与正式视频的勾选项；只在成功读到新视频时切换。"""
        if not sample_mode and self._before_sample is None:
            return
        items = [self.rule_list.item(i) for i in range(self.rule_list.count())]
        if sample_mode:
            if self._before_sample is None:
                checked = {item.data(Qt.UserRole): item.checkState() == Qt.Checked for item in items}
                self._before_sample = (checked, self.gap_spin.value(), self.background_check.isChecked(),
                                       self.tile_check.isChecked())
            states = {item.data(Qt.UserRole): bool(item.data(Qt.UserRole + 1)) for item in items}
            gap, reference, tile = 1.0, False, False
        else:
            assert self._before_sample is not None
            states, gap, reference, tile = self._before_sample
            self._before_sample = None
        self.rule_list.blockSignals(True)
        try:
            for item in items:
                enabled = bool(item.flags() & Qt.ItemIsEnabled)
                regular = not item.data(Qt.UserRole + 1)
                active = enabled and states.get(item.data(Qt.UserRole), regular)
                item.setCheckState(Qt.Checked if active else Qt.Unchecked)
        finally:
            self.rule_list.blockSignals(False)
        self.background_check.setChecked(reference)
        self.tile_check.setChecked(tile)
        self.gap_spin.setValue(gap)

    def load_video(self, path: str, *, sample_mode: bool = False) -> bool:
        """读取首帧；分析中不允许换源，读取失败则保留当前预览及规则。"""
        if self.worker is not None:
            return False
        frame, info = read_first_frame(path)
        if frame is None:
            QMessageBox.critical(self, "无法打开视频",
                                 "视频无法解码：文件可能已损坏或编码格式不受支持。")
            return False
        self.video_path = path
        self.video_info = info
        self.canvas.set_pixmap(bgr_to_pixmap(frame))
        self._switch_preset(sample_mode)
        size_mb = os.path.getsize(path) / 1024 / 1024
        self.file_label.setText(Path(path).name)
        self.file_label.setToolTip(path)
        self.info_label.setText(
            f"{info['width']}×{info['height']} · {info['fps']:.1f} fps · "
            f"{fmt_duration(info['duration'])} · {info['frames']} 帧 · {size_mb:.1f} MB")
        self.status_label.setText("就绪")
        self.progress.setValue(0)
        self._update_overlays()
        self._update_region_buttons()
        self._update_reference()
        return True

    def add_site(self) -> None:
        """新建点位。"""
        name, ok = QInputDialog.getText(self, "新建点位", "点位名称（如：图书馆一楼东侧通道）")
        if ok and name.strip():
            sid = self.ctx.db.insert_site(name.strip())
            self.refresh()
            self.site_combo.setCurrentIndex(self.site_combo.findData(sid))

    # ------------------------------------------------------------ 处理
    def start(self) -> None:
        """开始分析：登记视频记录，启动后台线程；界面不卡，可随时取消，进度与剩余时间实时刷新。"""
        if self.worker is not None:
            return
        rules = self._selected_rules()
        if not self.video_path or not rules:
            return
        reference_key = self._reference_key()
        use_background = self.background_check.isChecked()
        empty_reference = self.ctx.db.get_setting(reference_key) if use_background and reference_key else None
        info = self.video_info
        video_id = self.ctx.db.insert_video(
            str(Path(self.video_path).resolve()), fps=info.get("fps"), width=info.get("width"),
            height=info.get("height"), duration=info.get("duration"),
            site_id=self.site_combo.currentData(), imported_by=self.ctx.session.user_id,
            status="pending")
        self.ctx.db.add_audit("video_import", user_id=self.ctx.session.user_id,
                              target=f"video:{video_id}", detail=Path(self.video_path).name)
        self.current_video_id = video_id

        self.worker = VideoProcessWorker(
            db_path=self.ctx.db_path, config=self.ctx.config, rules=rules,
            video_path=self.video_path, video_id=video_id, max_gap_s=self.gap_spin.value(),
            empty_reference=empty_reference,
            use_first_frame_reference=use_background,
            tile_scan=not use_background and self.tile_check.isChecked(),
            parent=self)
        self.worker.progress.connect(self._on_progress)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.finished.connect(self._on_thread_finished)
        self._set_busy(True)
        self.status_label.setText("正在加载模型…")
        self.worker.start()

    def cancel(self) -> None:
        """请求取消正在进行的分析。"""
        if self.worker is not None:
            self.worker.stop()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("正在取消…")

    def _set_busy(self, busy: bool) -> None:
        self.cancel_btn.setEnabled(busy)
        for control in self._source_controls:
            control.setEnabled(not busy)
        self.rule_list.setEnabled(not busy)
        self.site_combo.setEnabled(not busy)
        self.background_check.setEnabled(not busy)
        self.busy_changed.emit(busy)
        self._update_region_buttons()
        self._update_reference()
        self._update_start_enabled()

    def _on_progress(self, progress: float, ts: float, eta: float) -> None:
        self.progress.setValue(int(progress * 1000))
        eta_text = f"，预计剩余 {fmt_duration(eta)}" if eta >= 0 else ""
        self.status_label.setText(f"分析中：视频时间 {ts:.1f}s{eta_text}")

    def _on_success(self, stats: dict) -> None:
        self.progress.setValue(1000)
        self.status_label.setText(
            f"<b style='color:#27ae60'>分析完成</b><br>"
            f"发现事件 <b>{stats['events_total']}</b> 条 · 检测目标 {stats['detections_total']} 个<br>"
            f"抽帧 {stats['frames_sampled']}/{stats['frames_total']} 帧"
            f"（比固定 5fps 少 {stats['sampling_reduction'] * 100:.0f}%）<br>"
            + (f"两阶段复核 {stats['recheck_total']} 次，升为可信 {stats['recheck_improved']} 次<br>"
               if stats.get("recheck_total") else "") +
            f"耗时 {stats['total_s']:.1f}s · {stats['throughput_x']:.2f}× 实时 · "
            f"单帧推理 {stats['infer_ms_avg']:.0f}ms")
        self.ctx.db.add_audit("video_processed", user_id=self.ctx.session.user_id,
                              target=f"video:{stats['video_id']}",
                              detail=f"events={stats['events_total']}")

    def _on_failed(self, message: str) -> None:
        self.status_label.setText(f"<b style='color:#e74c3c'>分析失败</b><br>{message}")
        QMessageBox.critical(self, "分析失败", message)

    def _on_cancelled(self) -> None:
        self.status_label.setText("已取消，已生成的事件会保留。")

    def _on_thread_finished(self) -> None:
        self.worker = None
        self._set_busy(False)
        if self.current_video_id is not None:
            self.processing_finished.emit(self.current_video_id)
