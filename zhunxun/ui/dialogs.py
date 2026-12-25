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
        self.cool_spin.setToolTip("从普通区域片段首次触发告警时起计，片段结束时不重置。")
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
                      "普通区域规则从首次告警起冷却，期间不启动新片段；独立轨迹另行计时。")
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
        """读取对话框里填写的规则，返回与 rules.json 相同结构的字典（区域为归一化坐标）。"""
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
    """管理员“新增用户”对话框：填写用户名、两次密码和角色；格式与强度由 auth 服务层最终校验。"""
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
        elif len(self.password.text()) < 8:
            QMessageBox.warning(self, "提示", "密码至少 8 位，且同时包含字母和数字。")
        elif self.password.text() != self.password2.text():
            QMessageBox.warning(self, "提示", "两次密码不一致。")
        else:
            self.accept()


class RegisterDialog(QDialog):
    """登录页的“注册账号”对话框，只能注册值班员。

    校验（用户名格式、两次密码一致、密码强度、重名）全部交给
    ``AuthManager.register``，界面只负责收集输入和显示错误，避免两处规则不一致。
    注册成功后 ``registered_username`` 保存新用户名，供登录页回填。
    """

    def __init__(self, auth, parent=None) -> None:
        super().__init__(parent)
        self.auth = auth
        self.registered_username: str | None = None
        self.setWindowTitle("注册账号")
        self.setMinimumWidth(360)
        # 父窗口（登录页）把 QLabel 设成白字；这里显式改回深色，否则浅底上看不见。
        self.setObjectName("registerDialog")
        self.setStyleSheet(
            "#registerDialog { background: #f4f6f9; }"
            "#registerDialog QLabel { color: #2c3e50; }"
            "#registerDialog QLineEdit { padding: 6px; border: 1px solid #ccd6e0;"
            " border-radius: 4px; background: white; color: #2c3e50; }")
        form = QFormLayout(self)
        tip = QLabel("注册后为“值班员”：可导入视频、查看和复核事件。\n"
                     "管理员账号请联系管理员在“用户管理”中创建。")
        tip.setWordWrap(True)
        form.addRow(tip)
        self.username = QLineEdit()
        self.username.setPlaceholderText("字母、数字、下划线、点、横杠或中文，最多 32 个字")
        self.password = QLineEdit()
        self.password.setPlaceholderText("至少 8 位，同时包含字母和数字")
        self.password2 = QLineEdit()
        for w in (self.password, self.password2):
            w.setEchoMode(QLineEdit.Password)
        form.addRow("用户名", self.username)
        form.addRow("密码", self.password)
        form.addRow("确认密码", self.password2)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #e74c3c;")
        form.addRow(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("注册")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._submit)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _submit(self) -> None:
        """提交注册；失败时在对话框内显示原因，不关闭窗口。"""
        from ..auth import AuthError

        name = self.username.text().strip()
        try:
            self.auth.register(name, self.password.text(), self.password2.text())
        except AuthError as exc:
            self.error.setText(str(exc))
            self.password.clear()
            self.password2.clear()
            return
        self.registered_username = name
        self.accept()


class PasswordDialog(QDialog):
    """“修改密码”对话框：原密码 + 两次新密码；真正的校验（原密码是否正确、强度）在 auth 服务层。"""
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
        if len(self.new.text()) < 8:
            QMessageBox.warning(self, "提示", "新密码至少 8 位，且同时包含字母和数字。")
        elif self.new.text() != self.new2.text():
            QMessageBox.warning(self, "提示", "两次新密码不一致。")
        else:
            self.accept()


class ForcePasswordDialog(QDialog):
    """首次用初始密码登录 admin 时强制修改密码；不改就不能进入主界面。

    原密码已知（admin123），只需输入两次新密码；校验与保存都走
    ``AuthManager.change_password``，失败时在对话框内提示，不关闭窗口。
    """

    def __init__(self, auth, token: str, user_id: int, parent=None) -> None:
        super().__init__(parent)
        self.auth, self.token, self.user_id = auth, token, user_id
        self.setWindowTitle("请先修改初始密码")
        self.setMinimumWidth(380)
        form = QFormLayout(self)
        tip = QLabel("当前管理员仍在使用初始密码 admin123，任何人都能登录。\n"
                     "为安全起见，请先设置新密码再进入系统。")
        tip.setWordWrap(True)
        form.addRow(tip)
        self.new = QLineEdit()
        self.new.setPlaceholderText("至少 8 位，同时包含字母和数字")
        self.new2 = QLineEdit()
        for w in (self.new, self.new2):
            w.setEchoMode(QLineEdit.Password)
        form.addRow("新密码", self.new)
        form.addRow("确认新密码", self.new2)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #e74c3c;")
        form.addRow(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("保存并进入")
        buttons.button(QDialogButtonBox.Cancel).setText("退出登录")
        buttons.accepted.connect(self._submit)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _submit(self) -> None:
        """保存新密码；不合规时显示原因并清空输入框。"""
        from ..auth import AuthError

        if self.new.text() != self.new2.text():
            self.error.setText("两次输入的新密码不一致")
            return
        try:
            self.auth.change_password(self.user_id, "admin123", self.new.text(), token=self.token)
        except AuthError as exc:
            self.error.setText(str(exc))
            self.new.clear()
            self.new2.clear()
            return
        self.accept()


__all__ = ["RuleDialog", "UserDialog", "RegisterDialog", "PasswordDialog", "ForcePasswordDialog",
           "CLASS_TEXT", "Qt"]
