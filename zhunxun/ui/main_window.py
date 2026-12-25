"""主窗口：左侧导航 + 页面堆栈 + 状态栏，并负责页面之间的联动。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .common import ROLE_TEXT, AppContext
from .dialogs import PasswordDialog
from .views import (
    EventDetailView,
    EventListView,
    ImportView,
    RulesView,
    StatisticsView,
    UsersView,
    VideoListView,
    AuditLogView,
)


class MainWindow(QMainWindow):
    """主窗口：左侧导航 + 右侧页面区。

    值班员看到 6 个页面（导入分析、视频任务、事件列表、事件详情、统计报表、规则配置），
    管理员另有“用户管理”“日志查询”。页面之间通过 Qt 信号联动，例如分析完成后自动跳到
    该视频的事件列表、在导入页点“编辑区域”打开规则编辑器。
    """
    logout_requested = Signal()

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._logging_out = False
        self.setWindowTitle("帧巡 FramePatrol - 校园夜间巡检视频事件分析")
        self.resize(1440, 900)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---------------- 导航栏
        nav = QFrame()
        nav.setObjectName("navBar")
        nav.setFixedWidth(210)
        nl = QVBoxLayout(nav)
        nl.setContentsMargins(0, 0, 0, 12)
        title = QLabel("帧巡")
        title.setObjectName("navTitle")
        sub = QLabel("FramePatrol 离线巡检")
        sub.setObjectName("navSub")
        nl.addWidget(title)
        nl.addWidget(sub)
        self.nav = QListWidget()
        self.nav.setObjectName("navList")
        nl.addWidget(self.nav, 1)
        user = QLabel(f"{ctx.session.username}（{ROLE_TEXT.get(ctx.session.role, ctx.session.role)}）")
        user.setObjectName("navUser")
        nl.addWidget(user)
        pwd = QPushButton("修改密码")
        pwd.setProperty("kind", "ghost")
        pwd.clicked.connect(self._change_password)
        out = QPushButton("退出登录")
        out.setProperty("kind", "ghost")
        out.clicked.connect(self._logout)
        for b in (pwd, out):
            row = QHBoxLayout()
            row.setContentsMargins(14, 0, 14, 0)
            row.addWidget(b)
            nl.addLayout(row)
        root.addWidget(nav)

        self.stack = QStackedWidget()
        self.stack.setObjectName("contentArea")
        root.addWidget(self.stack, 1)

        # ---------------- 页面
        self.tasks = VideoListView(ctx)
        self.importer = ImportView(ctx)
        self.events = EventListView(ctx)
        self.detail = EventDetailView(ctx)
        self.stats = StatisticsView(ctx)
        self.rules = RulesView(ctx)
        self.users = UsersView(ctx) if ctx.is_admin else None
        self.audit = AuditLogView(ctx) if ctx.is_admin else None

        self._pages: list[tuple[str, QWidget]] = [
            ("导入分析", self.importer),
            ("视频任务", self.tasks),
            ("事件列表", self.events),
            ("事件详情", self.detail),
            ("统计报表", self.stats),
            ("规则配置", self.rules),
        ]
        if self.users is not None:
            self._pages.append(("用户管理", self.users))
        if self.audit is not None:
            self._pages.append(("日志查询", self.audit))
        for text, page in self._pages:
            self.nav.addItem(QListWidgetItem(text))
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self._on_nav)

        # ---------------- 联动
        self.tasks.open_events.connect(self._show_video_events)
        self.tasks.video_deleted.connect(self._on_video_deleted)
        self.importer.busy_changed.connect(self.tasks.delete_btn.setDisabled)
        if self.users is not None:
            self.importer.busy_changed.connect(self.users.restore_btn.setDisabled)
            self.users.restored.connect(self._logout)
        self.events.open_event.connect(self._show_event)
        self.detail.back_requested.connect(lambda: self.goto(self.events))
        self.detail.status_changed.connect(lambda _eid: self.events.refresh())
        self.importer.edit_region_requested.connect(self.rules.open_rule_editor)
        self.rules.rules_changed.connect(self.importer.refresh)
        self.importer.processing_finished.connect(self._on_processed)
        self.importer.busy_changed.connect(
            lambda busy: self.statusBar().showMessage("后台分析中…" if busy else "就绪"))

        self.statusBar().showMessage("就绪")
        has_events = ctx.db.count("events") > 0
        self.goto(self.events if has_events else self.importer)

    # ------------------------------------------------------------ 导航
    def goto(self, page: QWidget) -> None:
        """切换到指定页面（同时同步左侧导航的选中项）。"""
        for i, (_, p) in enumerate(self._pages):
            if p is page:
                self.nav.setCurrentRow(i)
                return

    def _on_nav(self, row: int) -> None:
        if row < 0:
            return
        page = self._pages[row][1]
        self.stack.setCurrentWidget(page)
        if page not in (self.detail, self.importer) and hasattr(page, "refresh"):
            page.refresh()

    def _show_video_events(self, video_id: int) -> None:
        self.events.filter_video(video_id)
        self.goto(self.events)

    def _show_event(self, event_id: int, siblings: list) -> None:
        self.detail.load(event_id, siblings)
        self.goto(self.detail)

    def _on_video_deleted(self, video_id: int) -> None:
        if self.detail.event_id is not None and self.ctx.db.get_event(self.detail.event_id) is None:
            self.detail.clear_event()
        self.events.refresh()
        self.stats.refresh()
        self.statusBar().showMessage(f'视频 #{video_id} 的任务记录已移除', 5000)

    def _on_processed(self, video_id: int) -> None:
        self.tasks.refresh()
        self.stats.refresh()
        row = self.ctx.db.get_video(video_id)
        if row is None or row['status'] != 'done':
            self.events.refresh()
            state = '已取消' if row is not None and row['status'] == 'cancelled' else '未完成'
            self.statusBar().showMessage(f'视频 #{video_id} {state}，请查看任务状态', 10000)
            return
        self.detail.clear_event()
        self._show_video_events(video_id)
        n = self.events.table.rowCount()
        self.statusBar().showMessage(f'视频 #{video_id} 分析完成，共 {n} 条事件', 10000)

    # ------------------------------------------------------------ 账号
    def _change_password(self) -> None:
        dialog = PasswordDialog(self)
        if dialog.exec():
            try:
                self.ctx.auth.change_password(self.ctx.session.user_id, dialog.old.text(),
                                              dialog.new.text(), token=self.ctx.token)
                QMessageBox.information(self, "成功", "密码已修改。")
            except Exception as exc:
                QMessageBox.critical(self, "修改失败", str(exc))

    def _logout(self) -> None:
        if not self._confirm_stop_worker():
            return
        self._logging_out = True
        self.logout_requested.emit()
        self.close()

    def _confirm_stop_worker(self) -> bool:
        worker = self.importer.worker
        if worker is None:
            return True
        if QMessageBox.question(self, "正在分析", "后台仍在分析视频，确定中止并退出？"
                                ) != QMessageBox.Yes:
            return False
        worker.stop()
        worker.wait(15000)
        return True

    def closeEvent(self, event) -> None:  # noqa: N802
        """关闭窗口前：若后台分析仍在运行，先询问是否中止，避免数据库里留下“处理中”的视频。"""
        if not self._logging_out and not self._confirm_stop_worker():
            event.ignore()
            return
        self.detail.scrubber.release()
        event.accept()


__all__ = ["MainWindow", "Qt"]
