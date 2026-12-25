"""视图汇总与登录窗口。

8 个视图：登录、视频任务、导入与 ROI、事件列表、事件详情、统计报表、规则配置、
用户管理、审计日志（管理员额外两页）。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QPushButton, QVBoxLayout

from ..auth import AuthError, AuthManager
from .view_admin import RulesView, StatisticsView, UsersView, AuditLogView
from .view_events import EventDetailView, EventListView
from .view_tasks import ImportView, VideoListView


class LoginDialog(QDialog):
    """登录窗口；成功后 ``token`` 属性保存会话令牌。"""

    login_success = Signal(str)

    def __init__(self, auth: AuthManager, parent=None, *, allow_register: bool = True) -> None:
        """创建登录窗口。

        Args:
            auth: 认证管理器。
            parent: Qt 父对象。
            allow_register: 是否显示“注册账号”入口（由 config.auth.allow_register 控制）。
        """
        super().__init__(parent)
        self.auth = auth
        self.token: str | None = None
        self.setWindowTitle("帧巡 FramePatrol - 登录")
        self.setFixedSize(420, 500)
        self.setObjectName("loginDialog")
        self.setStyleSheet("""
            #loginDialog { background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                           stop:0 #1f2d3d, stop:1 #2e86c1); }
            QLabel { color: white; }
            QLineEdit { padding: 10px; font-size: 14px; border-radius: 4px; border: none;
                        background: white; color: #2c3e50; }
            QPushButton { padding: 10px; font-size: 15px; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(48, 40, 48, 36)
        layout.setSpacing(12)
        logo = QLabel("帧巡")
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet("font-size: 40px; font-weight: bold; letter-spacing: 8px;")
        sub = QLabel("FramePatrol · 校园夜间巡检视频事件分析")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color: #c8d3de; margin-bottom: 18px;")
        layout.addWidget(logo)
        layout.addWidget(sub)

        self.username = QLineEdit()
        self.username.setPlaceholderText("用户名")
        self.password = QLineEdit()
        self.password.setPlaceholderText("密码")
        self.password.setEchoMode(QLineEdit.Password)
        self.password.returnPressed.connect(self.try_login)
        self.username.returnPressed.connect(self.password.setFocus)
        layout.addWidget(self.username)
        layout.addWidget(self.password)

        self.login_btn = QPushButton("登 录")
        self.login_btn.clicked.connect(self.try_login)
        layout.addWidget(self.login_btn)
        self.register_btn = QPushButton("没有账号？注册")
        self.register_btn.setFlat(True)
        self.register_btn.setCursor(Qt.PointingHandCursor)
        self.register_btn.setStyleSheet(
            "QPushButton { color: #d6eaf8; background: transparent; border: none;"
            " padding: 2px; font-size: 13px; text-decoration: underline; }")
        self.register_btn.clicked.connect(self.open_register)
        self.register_btn.setVisible(allow_register)
        layout.addWidget(self.register_btn)
        self.error = QLabel("")
        self.error.setAlignment(Qt.AlignCenter)
        self.error.setStyleSheet("color: #ffb3a7;")
        layout.addWidget(self.error)
        layout.addStretch()
        if auth.is_default_admin_password():
            hint = QLabel("首次使用：默认账号 admin，密码 admin123\n首次登录会要求设置新密码")
            hint.setAlignment(Qt.AlignCenter)
            hint.setStyleSheet("color: #ffe08a; font-size: 12px;")
            layout.addWidget(hint)
        foot = QLabel("全离线运行 · 视频不出本机")
        foot.setAlignment(Qt.AlignCenter)
        foot.setStyleSheet("color: #8aa0b6; font-size: 11px;")
        layout.addWidget(foot)

    def open_register(self) -> None:
        """打开注册对话框；成功后回填用户名，提示用新账号登录。"""
        from .dialogs import RegisterDialog

        dialog = RegisterDialog(self.auth, self)
        if dialog.exec() and dialog.registered_username:
            self.username.setText(dialog.registered_username)
            self.password.clear()
            self.password.setFocus()
            self.error.setStyleSheet("color: #abebc6;")
            self.error.setText("注册成功，请输入密码登录")

    def try_login(self) -> None:
        """校验输入并登录；失败时显示原因，成功后保存 token 并关闭窗口。"""
        self.error.setStyleSheet("color: #ffb3a7;")
        name, pwd = self.username.text().strip(), self.password.text()
        if not name or not pwd:
            self.error.setText("请输入用户名和密码")
            return
        try:
            self.token = self.auth.authenticate(name, pwd)
        except AuthError as exc:
            self.error.setText(str(exc))
            self.password.clear()
            return
        self.login_success.emit(self.token)
        self.accept()


__all__ = [
    "LoginDialog",
    "VideoListView",
    "ImportView",
    "EventListView",
    "EventDetailView",
    "StatisticsView",
    "RulesView",
    "UsersView",
    "AuditLogView",
]
