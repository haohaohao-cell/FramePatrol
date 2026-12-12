"""对话框：规则编辑（含 ROI 标定）、新增用户、修改密码。"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from ..ai_core.detector import KEEP_CLASSES
from .common import EVENT_TYPE_TEXT, ROLE_TEXT, SEVERITY_TEXT, bgr_to_pixmap, read_first_frame
from .roi_canvas import RoiCanvas, has_area

CLASS_TEXT = {
    0: "人", 1: "自行车", 2: "汽车", 3: "摩托/电动车", 5: "公交车", 7: "卡车",
    24: "背包", 26: "手提包", 28: "行李箱", 56: "椅子", 62: "电视/显示器",
}


class RuleDialog(QDialog):
    """新增/编辑规则，在参考帧上直接画 ROI。"""

    def __init__(self, parent=None, *, rule: dict[str, Any] | None = None,
                 background: QPixmap | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("编辑区域规则" if rule else "新建区域规则")
        self.resize(1100, 680)
        rule = rule or {
            "name": "", "event_type": "passage_blocked", "classes": [0],
            "polygon": [], "dwell_s": 8, "conf_thr": 0.45, "cooldown_s": 30,
            "severity": "high", "enabled": True,
        }

        root = QHBoxLayout(self)

        # 左：ROI 画布
        left = QVBoxLayout()
        self.canvas = RoiCanvas(editable=True)
        self.canvas.set_pixmap(background)
        self.canvas.set_polygon(rule.get("polygon") or [])
        left.addWidget(self.canvas, 1)
        tools = QHBoxLayout()
        draw_mode = QComboBox()
        draw_mode.addItems(["逐点绘制", "自由描边"])
        draw_mode.currentIndexChanged.connect(lambda index: self.canvas.set_freehand(index == 1))
        tools.addWidget(draw_mode)
        bg_btn = QPushButton("选择参考帧")
        bg_btn.setToolTip("选择视频或图片作为绘制背景")
        bg_btn.setProperty("kind", "ghost")
        bg_btn.clicked.connect(self._choose_background)
        clear_btn = QPushButton("清空区域")
        clear_btn.setProperty("kind", "ghost")
        clear_btn.clicked.connect(self.canvas.clear_points)
        full_btn = QPushButton("整幅画面")
        full_btn.setProperty("kind", "ghost")
        full_btn.clicked.connect(
            lambda: (self.canvas.set_polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                     self.canvas.changed.emit()))
        for b in (bg_btn, clear_btn, full_btn):
            tools.addWidget(b)
        tools.addStretch()
        left.addLayout(tools)
        root.addLayout(left, 3)

        # 右：参数
        right = QVBoxLayout()
        form_box = QGroupBox("规则参数")
        form = QFormLayout(form_box)
        self.name_edit = QLineEdit(str(rule["name"]))
        self.type_combo = QComboBox()
        self.type_combo.setEditable(True)
        for key, text in EVENT_TYPE_TEXT.items():
            self.type_combo.addItem(text, key)
        idx = self.type_combo.findData(rule["event_type"])
        if idx >= 0:
            self.type_combo.setCurrentIndex(idx)
        else:
            self.type_combo.setEditText(str(rule["event_type"]))
        self.dwell_spin = self._spin(0, 3600, rule["dwell_s"], 1, " 秒")
        self.conf_spin = self._spin(0.05, 0.95, rule["conf_thr"], 0.05, "", 2)
        self.cool_spin = self._spin(0, 3600, rule["cooldown_s"], 5, " 秒")
        self.sev_combo = QComboBox()
        for key, text in SEVERITY_TEXT.items():
            self.sev_combo.addItem(text, key)
        self.sev_combo.setCurrentIndex(max(0, self.sev_combo.findData(rule["severity"])))
        self.enabled_check = QCheckBox("默认勾选")
        self.enabled_check.setChecked(bool(rule.get("enabled", True)))
        form.addRow("区域名称", self.name_edit)
        form.addRow("区域类型", self.type_combo)
        form.addRow("持续时长 dwell", self.dwell_spin)
        form.addRow("置信度阈值", self.conf_spin)
        form.addRow("冷却时间", self.cool_spin)
        form.addRow("严重等级", self.sev_combo)
        form.addRow("", self.enabled_check)
        right.addWidget(form_box)

        cls_box = QGroupBox("检测类别")
        grid = QGridLayout(cls_box)
        self.class_checks: dict[int, QCheckBox] = {}
        selected = {int(c) for c in rule["classes"]}
        for i, (cid, name) in enumerate(KEEP_CLASSES.items()):
            cb = QCheckBox(f"{CLASS_TEXT.get(cid, name)}")
            cb.setToolTip(f"COCO {cid}: {name}")
            cb.setChecked(cid in selected)
            self.class_checks[cid] = cb
            grid.addWidget(cb, i // 2, i % 2)
        right.addWidget(cls_box)

        hint = QLabel("命中判定：检测框底边中点落在区域内，且持续 ≥ dwell 秒；"
                      "同一规则两次告警至少间隔冷却时间。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#7f8c8d;")
        right.addWidget(hint)
        right.addStretch()

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        right.addWidget(buttons)
        root.addLayout(right, 2)

    @staticmethod
    def _spin(lo, hi, value, step, suffix, decimals=1) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(float(value))
        spin.setSuffix(suffix)
        return spin

    def _choose_background(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考帧", "", "视频或图片 (*.mp4 *.avi *.mov *.mkv *.jpg *.png)")
        if not path:
            return
        if path.lower().endswith((".jpg", ".jpeg", ".png")):
            self.canvas.set_pixmap(QPixmap(path))
            return
        frame, _ = read_first_frame(path)
        if frame is None:
            QMessageBox.warning(self, "无法读取", "视频打不开，请换一个文件。")
            return
        self.canvas.set_pixmap(bgr_to_pixmap(frame))

    def _accept(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "缺少名称", "请填写区域名称。")
            return
        if not self.type_combo.currentText().strip():
            QMessageBox.warning(self, "缺少类型", "请选择或填写区域类型。")
            return
        if not has_area(self.canvas.polygon()):
            QMessageBox.warning(self, "区域不完整", "请在画面上圈出有面积的区域。")
            return
        if not any(cb.isChecked() for cb in self.class_checks.values()):
            QMessageBox.warning(self, "缺少类别", "请至少勾选一个检测类别。")
            return
        self.accept()

    def value(self) -> dict[str, Any]:
        event_type = self.type_combo.currentData()
        if event_type is None or self.type_combo.currentText() != self.type_combo.itemText(
                self.type_combo.currentIndex()):
            event_type = self.type_combo.currentText().strip()
        return {
            "name": self.name_edit.text().strip(),
            "event_type": event_type,
            "classes": [cid for cid, cb in self.class_checks.items() if cb.isChecked()],
            "polygon": [list(p) for p in self.canvas.polygon()],
            "dwell_s": self.dwell_spin.value(),
            "conf_thr": self.conf_spin.value(),
            "cooldown_s": self.cool_spin.value(),
            "severity": self.sev_combo.currentData(),
            "enabled": self.enabled_check.isChecked(),
        }


class UserDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("新增用户")
        form = QFormLayout(self)
        self.username = QLineEdit()
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.Password)
        self.password2 = QLineEdit()
        self.password2.setEchoMode(QLineEdit.Password)
        self.role = QComboBox()
        for key, text in ROLE_TEXT.items():
            self.role.addItem(text, key)
        self.role.setCurrentIndex(self.role.findData("operator"))
        form.addRow("用户名", self.username)
        form.addRow("密码", self.password)
        form.addRow("确认密码", self.password2)
        form.addRow("角色", self.role)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _accept(self) -> None:
        if not self.username.text().strip():
            QMessageBox.warning(self, "提示", "请填写用户名。")
        elif len(self.password.text()) < 6:
            QMessageBox.warning(self, "提示", "密码至少 6 位。")
        elif self.password.text() != self.password2.text():
            QMessageBox.warning(self, "提示", "两次密码不一致。")
        else:
            self.accept()


class PasswordDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("修改密码")
        form = QFormLayout(self)
        self.old = QLineEdit()
        self.new = QLineEdit()
        self.new2 = QLineEdit()
        for w in (self.old, self.new, self.new2):
            w.setEchoMode(QLineEdit.Password)
        form.addRow("原密码", self.old)
        form.addRow("新密码", self.new)
        form.addRow("确认新密码", self.new2)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _accept(self) -> None:
        if len(self.new.text()) < 6:
            QMessageBox.warning(self, "提示", "新密码至少 6 位。")
        elif self.new.text() != self.new2.text():
            QMessageBox.warning(self, "提示", "两次新密码不一致。")
        else:
            self.accept()


__all__ = ["RuleDialog", "UserDialog", "PasswordDialog", "CLASS_TEXT", "Qt"]
