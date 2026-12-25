"""统计报表、规则配置、用户管理（含备份恢复）、日志查询（审计日志 + 运行日志）。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QDate, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import viz
from ..auth import AuthError
from .common import (
    ACTION_TEXT,
    EVENT_TYPE_TEXT,
    ROLE_TEXT,
    SEVERITY_COLOR,
    SEVERITY_TEXT,
    AppContext,
    StatCard,
    bgr_to_pixmap,
    make_table,
    page_title,
    read_first_frame,
    selected_key,
    set_row,
)
from .dialogs import CLASS_TEXT, PasswordDialog, RuleDialog, UserDialog


# ===================================================================== 统计
class StatisticsView(QWidget):
    """统计报表页：5 张数字卡片 + 4 张图（按规则、严重等级、按点位、复核状态）。"""
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        header = QHBoxLayout()
        header.addWidget(page_title("统计报表", "按规则、等级、点位与复核结果汇总"))
        header.addStretch()
        refresh = QPushButton("刷新")
        refresh.setProperty("kind", "ghost")
        refresh.clicked.connect(self.refresh)
        header.addWidget(refresh)
        layout.addLayout(header)

        cards = QHBoxLayout()
        self.cards = {
            "videos": StatCard("巡检视频（段）", "#3498db"),
            "hours": StatCard("视频总时长（分钟）", "#9b59b6"),
            "events": StatCard("告警事件（条）", "#e74c3c"),
            "pending": StatCard("待复核（条）", "#f39c12"),
            "fa_rate": StatCard("误报率（已复核）", "#27ae60"),
        }
        for card in self.cards.values():
            cards.addWidget(card)
        layout.addLayout(cards)

        self.figure = Figure(figsize=(10, 6))
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas, 1)
        self.refresh()

    def refresh(self) -> None:
        """重新统计并重画卡片和图表。"""
        s = self.ctx.db.event_stats()
        self.cards["videos"].set_value(s["videos"])
        self.cards["hours"].set_value(f"{s['duration_total'] / 60:.1f}")
        self.cards["events"].set_value(s["events"])
        self.cards["pending"].set_value(s["pending"])
        reviewed = s["confirmed"] + s["false_alarm"]
        self.cards["fa_rate"].set_value(
            f"{s['false_alarm_rate'] * 100:.1f}%" if reviewed else "—")
        viz.draw_dashboard(self.figure, s)
        self.canvas.draw_idle()


# ===================================================================== 规则
class RulesView(QWidget):
    """规则配置页：查看全部规则；管理员可新增、编辑（含画区域）、删除、JSON 导入导出，值班员只读。"""
    rules_changed = Signal()

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        header = QHBoxLayout()
        header.addWidget(page_title(
            "规则配置", "区域 + 类别 + 持续时长 + 冷却；新增事件类型只需加规则，无需改代码"))
        header.addStretch()
        self.add_btn = QPushButton("新增规则")
        self.edit_btn = QPushButton("编辑 / 标定区域")
        self.del_btn = QPushButton("删除")
        self.del_btn.setProperty("kind", "danger")
        self.import_btn = QPushButton("从 JSON 导入")
        self.export_btn = QPushButton("导出 JSON")
        for b in (self.import_btn, self.export_btn):
            b.setProperty("kind", "ghost")
        for b in (self.add_btn, self.edit_btn, self.del_btn, self.import_btn, self.export_btn):
            header.addWidget(b)
        layout.addLayout(header)

        self.table = make_table(["ID", "名称", "事件类型", "检测类别", "持续", "置信度", "冷却",
                                 "等级", "状态"], stretch_col=3)
        self.table.doubleClicked.connect(self.edit_rule)
        layout.addWidget(self.table)
        self.readonly_label = QLabel(
            "当前账号为值班员：可查看规则；新增/编辑/删除/导入会被拒绝并写入审计日志。"
        )
        self.readonly_label.setStyleSheet("color:#e67e22;")
        layout.addWidget(self.readonly_label)

        self.add_btn.clicked.connect(self.add_rule)
        self.edit_btn.clicked.connect(self.edit_rule)
        self.del_btn.clicked.connect(self.delete_rule)
        self.import_btn.clicked.connect(self.import_json)
        self.export_btn.clicked.connect(self.export_json)
        self.readonly_label.setVisible(not ctx.is_admin)
        self.refresh()

    def _require_admin(self, action: str) -> bool:
        """服务层权限校验：值班员点击修改也会被拒并留审计，而不是只藏按钮。"""

        try:
            self.ctx.auth.require_admin(self.ctx.token, action=action)
            return True
        except AuthError as exc:
            QMessageBox.warning(
                self, "没有权限",
                f"{exc}\n\n本次越权尝试已写入审计日志，管理员可在“审计日志”中查看。",
            )
            return False

    def refresh(self) -> None:
        """重新加载规则列表。"""
        rows = self.ctx.db.list_rules()
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            classes = "、".join(CLASS_TEXT.get(int(c), str(c)) for c in json.loads(r["classes"]))
            set_row(self.table, i, [
                r["id"], r["name"], EVENT_TYPE_TEXT.get(r["event_type"], r["event_type"]),
                classes, f"{r['dwell_s']:g}s", f"{r['conf_thr']:.2f}", f"{r['cooldown_s']:g}s",
                SEVERITY_TEXT.get(r["severity"], r["severity"]),
                "启用" if r["enabled"] else "停用",
            ], colors={7: SEVERITY_COLOR.get(r["severity"], "#2c3e50"),
                       8: "#27ae60" if r["enabled"] else "#95a5a6"}, key=r["id"])

    def _background(self):
        """用最近一段视频的首帧作为标定参考。"""
        for v in self.ctx.db.list_videos():
            if Path(v["path"]).exists():
                frame, _ = read_first_frame(v["path"])
                if frame is not None:
                    return bgr_to_pixmap(frame)
        return None

    def _rule_dict(self, row) -> dict:
        return {
            "name": row["name"], "event_type": row["event_type"],
            "classes": json.loads(row["classes"]), "polygon": json.loads(row["polygon"]),
            "dwell_s": row["dwell_s"], "conf_thr": row["conf_thr"],
            "cooldown_s": row["cooldown_s"], "severity": row["severity"],
            "enabled": bool(row["enabled"]),
        }

    def _save(self, dialog: RuleDialog, rule_id: int | None) -> bool:
        if not self._require_admin("rule_save"):
            return False
        value = dialog.value()
        names = {r["name"]: r["id"] for r in self.ctx.db.list_rules()}
        if value["name"] in names and names[value["name"]] != rule_id:
            QMessageBox.warning(self, "名称重复", "已存在同名规则，请换一个名称。")
            return False
        rid = self.ctx.db.save_rule(value, rule_id)
        self.ctx.db.add_audit("rule_create" if rule_id is None else "rule_update",
                              user_id=self.ctx.session.user_id, target=f"rule:{rid}",
                              detail=json.dumps(value, ensure_ascii=False))
        self.refresh()
        self.rules_changed.emit()
        return True

    def add_rule(self) -> None:
        """新增规则（打开编辑器，以最近视频首帧为背景）。"""
        self.open_rule_editor(None, self._background())

    def edit_rule(self) -> None:
        """编辑选中的规则。"""
        rid = selected_key(self.table)
        if rid is None:
            return
        self.open_rule_editor(int(rid), self._background())

    def open_rule_editor(self, rule_id: int | None, background: QPixmap | None) -> None:
        """打开规则编辑对话框（规则页与导入页共用）。

        权限在服务层校验：值班员调用会被拒绝并写入审计日志。

        Args:
            rule_id: 要编辑的规则 ID；None 表示新增。
            background: 区域标定用的参考画面，可为 None。
        """
        if not self._require_admin("rule_create" if rule_id is None else "rule_update"):
            return
        row = self.ctx.db.get_rule(rule_id) if rule_id is not None else None
        if rule_id is not None and row is None:
            return
        rule = self._rule_dict(row) if row is not None else None
        dialog = RuleDialog(self.window(), rule=rule, background=background)
        while dialog.exec():
            if self._save(dialog, rule_id):
                break

    def delete_rule(self) -> None:
        """删除选中的规则；历史事件保留，只是不再显示规则名。"""
        if not self._require_admin("rule_delete"):
            return
        rid = selected_key(self.table)
        if rid is None:
            return
        if QMessageBox.question(self, "删除规则",
                                "删除后历史事件保留，但不再显示规则名。确定删除？"
                                ) != QMessageBox.Yes:
            return
        self.ctx.db.delete_rule(int(rid))
        self.ctx.db.add_audit("rule_delete", user_id=self.ctx.session.user_id,
                              target=f"rule:{rid}")
        self.refresh()
        self.rules_changed.emit()

    def import_json(self) -> None:
        """从 JSON 文件导入规则（同名规则会被更新）。"""
        from ..ai_core.rule_engine import RuleError, load_rules

        if not self._require_admin("rule_import"):
            return
        path, _ = QFileDialog.getOpenFileName(self, "导入规则", str(self.ctx.resources_dir),
                                              "JSON (*.json)")
        if not path:
            return
        try:
            rules = load_rules(path)
        except RuleError as exc:
            QMessageBox.critical(self, "规则文件有误", str(exc))
            return
        ids = self.ctx.db.sync_rules([r.as_dict() for r in rules])
        self.ctx.db.add_audit("rule_import", user_id=self.ctx.session.user_id, target=path,
                              detail=f"{len(ids)} 条")
        self.refresh()
        self.rules_changed.emit()
        QMessageBox.information(self, "导入完成", f"已导入/更新 {len(ids)} 条规则。")

    def export_json(self) -> None:
        """把全部规则导出为 JSON 文件，可在其他电脑导入。"""
        path, _ = QFileDialog.getSaveFileName(self, "导出规则", "rules_export.json",
                                              "JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(self.ctx.db.rules_as_dicts(), ensure_ascii=False,
                                             indent=2), encoding="utf-8")
            QMessageBox.information(self, "导出完成", f"已保存到 {path}")


# ===================================================================== 用户
class UsersView(QWidget):
    """用户管理：账号与备份恢复；审计日志已拆成独立页面。"""
    restored = Signal()

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.addWidget(page_title("用户管理", "账号管理、数据备份；操作留痕见“审计日志”"))
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)

        # 用户
        users = QWidget()
        ul = QVBoxLayout(users)
        bar = QHBoxLayout()
        self.add_btn = QPushButton("新增用户")
        self.toggle_btn = QPushButton("停用 / 启用")
        self.toggle_btn.setProperty("kind", "ghost")
        self.pwd_btn = QPushButton("修改我的密码")
        self.pwd_btn.setProperty("kind", "ghost")
        bar.addWidget(self.add_btn)
        bar.addWidget(self.toggle_btn)
        bar.addStretch()
        bar.addWidget(self.pwd_btn)
        ul.addLayout(bar)
        self.user_table = make_table(["ID", "用户名", "角色", "状态", "创建时间", "最后登录"])
        ul.addWidget(self.user_table)
        tabs.addTab(users, "账号")

        # 备份恢复
        backup = QWidget()
        bl = QGridLayout(backup)
        self.backup_btn = QPushButton("立即备份数据库")
        self.restore_btn = QPushButton("从备份恢复…")
        self.restore_btn.setProperty("kind", "danger")
        self.backup_info = QLabel()
        self.backup_info.setWordWrap(True)
        bl.addWidget(QLabel("备份包含账号、点位、视频记录、规则、事件、证据索引与审计日志。"
                            "证据图片位于 data/evidence，请一并拷贝。"), 0, 0, 1, 2)
        bl.addWidget(self.backup_btn, 1, 0)
        bl.addWidget(self.restore_btn, 1, 1)
        bl.addWidget(self.backup_info, 2, 0, 1, 2)
        bl.setRowStretch(3, 1)
        tabs.addTab(backup, "备份恢复")

        self.add_btn.clicked.connect(self.add_user)
        self.toggle_btn.clicked.connect(self.toggle_user)
        self.pwd_btn.clicked.connect(self.change_password)
        self.backup_btn.clicked.connect(self.backup)
        self.restore_btn.clicked.connect(self.restore)
        self.refresh()

    def refresh(self) -> None:
        """重新加载用户列表（需要管理员权限）。"""
        try:
            rows = self.ctx.auth.list_users(self.ctx.token)
        except AuthError as exc:
            QMessageBox.warning(self, "没有权限", str(exc))
            return
        self.user_table.setRowCount(len(rows))
        for i, u in enumerate(rows):
            active = u["status"] == "active"
            set_row(self.user_table, i, [
                u["id"], u["username"], ROLE_TEXT.get(u["role"], u["role"]),
                "正常" if active else "已停用", u["created_at"] or "", u["last_login"] or "从未登录",
            ], colors={3: "#27ae60" if active else "#e74c3c"}, key=u["id"])
        self.backup_info.setText(f"数据库位置：{self.ctx.db_path}")

    def add_user(self) -> None:
        """新增用户（可指定角色）。"""
        dialog = UserDialog(self)
        if not dialog.exec():
            return
        try:
            self.ctx.auth.create_user(
                dialog.username.text().strip(), dialog.password.text(),
                role=dialog.role.currentData(), token=self.ctx.token,
            )
        except Exception as exc:  # 用户名重复、弱口令等
            QMessageBox.critical(self, "创建失败", f"{exc}")
            return
        self.refresh()

    def toggle_user(self) -> None:
        """停用或重新启用选中的账号（不能停用自己）。"""
        uid = selected_key(self.user_table)
        if uid is None:
            return
        if int(uid) == self.ctx.session.user_id:
            QMessageBox.warning(self, "提示", "不能停用当前登录的账号。")
            return
        user = self.ctx.db.get_user(int(uid))
        new = "disabled" if user["status"] == "active" else "active"
        try:
            self.ctx.auth.set_user_status(int(uid), new, token=self.ctx.token)
        except Exception as exc:
            QMessageBox.critical(self, "操作失败", str(exc))
            return
        self.refresh()

    def change_password(self) -> None:
        """修改当前登录账号的密码。"""
        dialog = PasswordDialog(self)
        if not dialog.exec():
            return
        try:
            self.ctx.auth.change_password(
                self.ctx.session.user_id, dialog.old.text(), dialog.new.text(),
                token=self.ctx.token,
            )
        except Exception as exc:
            QMessageBox.critical(self, "修改失败", str(exc))
            return
        QMessageBox.information(self, "成功", "密码已修改。")

    def backup(self) -> None:
        """备份数据库到指定文件（SQLite 在线备份，不影响使用）。"""
        try:
            self.ctx.auth.require_admin(self.ctx.token, action="db_backup")
        except AuthError as exc:
            QMessageBox.warning(self, "没有权限", str(exc))
            return
        default = self.ctx.data_dir / "backups" / f"zhunxun_{datetime.now():%Y%m%d_%H%M%S}.db"
        try:
            default.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            default = Path.home() / default.name
        path, _ = QFileDialog.getSaveFileName(self, "备份数据库", str(default), "SQLite (*.db)")
        if not path:
            return
        try:
            self.ctx.db.backup(path)
        except Exception as exc:
            QMessageBox.critical(self, "备份失败", str(exc))
            return
        self.ctx.db.add_audit("db_backup", user_id=self.ctx.session.user_id, target=path)
        self.refresh()
        QMessageBox.information(self, "备份完成",
                                f"已备份到：\n{path}\n\n事件 {self.ctx.db.count('events')} 条，"
                                f"证据 {self.ctx.db.count('evidence')} 条。")

    def restore(self) -> None:
        """从备份文件恢复数据库；恢复前会先把当前数据另存一份，防止误操作。"""
        try:
            self.ctx.auth.require_admin(self.ctx.token, action="db_restore")
        except AuthError as exc:
            QMessageBox.warning(self, "没有权限", str(exc))
            return
        if not self.restore_btn.isEnabled():
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择备份文件",
                                              str(self.ctx.data_dir / "backups"), "SQLite (*.db)")
        if not path:
            return
        if QMessageBox.warning(self, "确认恢复", "恢复会覆盖当前数据库并重新登录，恢复前会自动备份。继续？",
                               QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        safety = self.ctx.data_dir / 'backups' / f'before_restore_{datetime.now():%Y%m%d_%H%M%S_%f}.db'
        try:
            self.ctx.db.backup(safety)
            self.ctx.db.restore_from(path, require_admin=True)
        except Exception as exc:
            QMessageBox.critical(self, '恢复失败', str(exc))
            return
        try:
            self.ctx.db.add_audit('db_restore', user_id=self.ctx.session.user_id, target=path,
                                  detail=f'恢复前备份：{safety}')
        except Exception as exc:
            QMessageBox.warning(self, '恢复已完成，但未写入审计',
                                f'{exc}\n恢复前备份：{safety}\n请重新登录。')
        else:
            QMessageBox.information(self, '恢复完成',
                                    f'恢复前的数据已另存为：{safety}\n请使用恢复后的账号重新登录。')
        finally:
            # 旧界面中的账号、事件编号和视频路径可能已不属于恢复后的数据库。
            self.restored.emit()


# ===================================================================== 日志
LOG_LEVEL_COLOR = {"WARNING": "#e67e22", "ERROR": "#e74c3c", "CRITICAL": "#c0392b"}
# 表格最多显示多少条；导出不受此限制
LOG_TABLE_LIMIT = 1000


def _date_edit(default: QDate) -> QDateEdit:
    """带日历弹窗的日期选择框。"""
    edit = QDateEdit(default)
    edit.setCalendarPopup(True)
    edit.setDisplayFormat("yyyy-MM-dd")
    return edit


class AuditLogView(QWidget):
    """日志页（仅管理员）：审计日志 + 运行日志两个页签，都能按条件查询并导出 CSV。

    * 审计日志：数据库 audit_logs 表，记录谁在什么时候做了什么（登录、越权、改规则、复核……）。
    * 运行日志：``logs/zhunxun.log`` 等文件，记录程序运行过程（模型加载、分析进度、异常堆栈）。
    """

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.addWidget(page_title("日志查询", "审计日志记录谁做了什么；运行日志记录程序运行过程与异常"))
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        tabs.addTab(self._build_audit_tab(), "审计日志")
        tabs.addTab(self._build_runtime_tab(), "运行日志")
        self.refresh()

    # ------------------------------------------------------------ 审计日志
    def _build_audit_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        bar = QHBoxLayout()
        self.audit_user = QComboBox()
        self.audit_action = QComboBox()
        self.audit_since = _date_edit(QDate.currentDate().addDays(-30))
        self.audit_until = _date_edit(QDate.currentDate())
        self.audit_keyword = QLineEdit()
        self.audit_keyword.setPlaceholderText("搜索对象 / 详情")
        self.audit_keyword.returnPressed.connect(self.refresh_audit)
        search = QPushButton("查询")
        search.clicked.connect(self.refresh_audit)
        export = QPushButton("导出 CSV")
        export.setProperty("kind", "ghost")
        export.clicked.connect(self.export_audit)
        for label, widget in (("用户", self.audit_user), ("操作", self.audit_action),
                              ("从", self.audit_since), ("到", self.audit_until)):
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addWidget(self.audit_keyword, 1)
        bar.addWidget(search)
        bar.addWidget(export)
        lay.addLayout(bar)
        self.audit_count = QLabel()
        lay.addWidget(self.audit_count)
        self.table = make_table(["ID", "时间", "用户", "操作", "对象", "详情"], stretch_col=5)
        lay.addWidget(self.table, 1)
        return page

    def _audit_filters(self) -> dict:
        return {
            "username": self.audit_user.currentData(),
            "action": self.audit_action.currentData(),
            "since": self.audit_since.date().toString("yyyy-MM-dd"),
            "until": self.audit_until.date().toString("yyyy-MM-dd"),
            "keyword": self.audit_keyword.text().strip() or None,
        }

    def _fill_audit_choices(self) -> None:
        """刷新“用户”“操作”下拉框，保留当前选择。"""
        user, action = self.audit_user.currentData(), self.audit_action.currentData()
        self.audit_user.blockSignals(True)
        self.audit_action.blockSignals(True)
        self.audit_user.clear()
        self.audit_user.addItem("全部", None)
        for u in self.ctx.db.list_users():
            self.audit_user.addItem(u["username"], u["username"])
        self.audit_action.clear()
        self.audit_action.addItem("全部", None)
        for a in self.ctx.db.audit_actions():
            self.audit_action.addItem(ACTION_TEXT.get(a, a), a)
        self.audit_user.setCurrentIndex(max(self.audit_user.findData(user), 0))
        self.audit_action.setCurrentIndex(max(self.audit_action.findData(action), 0))
        self.audit_user.blockSignals(False)
        self.audit_action.blockSignals(False)

    def _check_admin(self, action: str) -> bool:
        """服务层权限校验；值班员即使拿到本页也会被拒并写审计。"""
        try:
            self.ctx.auth.require_admin(self.ctx.token, action=action)
            return True
        except AuthError as exc:
            QMessageBox.warning(self, "没有权限", str(exc))
            return False

    def refresh_audit(self) -> None:
        """按当前筛选条件查询审计日志。"""
        if not self._check_admin("audit_view"):
            return
        rows = self.ctx.db.query_audit(**self._audit_filters(), limit=LOG_TABLE_LIMIT)
        self.table.setRowCount(len(rows))
        for i, a in enumerate(rows):
            denied = a["action"] in {"permission_denied", "login_failed"}
            set_row(self.table, i, [
                a["id"], a["created_at"], a["username"] or "-",
                ACTION_TEXT.get(a["action"], a["action"]), a["target"] or "", a["detail"] or "",
            ], colors={3: "#e74c3c"} if denied else None)
        more = "（只显示最近 1000 条，导出不受限）" if len(rows) >= LOG_TABLE_LIMIT else ""
        self.audit_count.setText(f"共 {len(rows)} 条{more}")

    def export_audit(self) -> None:
        """把当前筛选结果（不限条数）导出为 CSV。"""
        from ..exporter import ExportError, default_export_name, export_audit_csv

        if not self._check_admin("audit_export"):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出审计日志", str(self._export_dir() / default_export_name("审计日志", "csv")),
            "CSV (*.csv)")
        if not path:
            return
        rows = self.ctx.db.query_audit(**self._audit_filters(), limit=None)
        try:
            export_audit_csv(rows, path, ACTION_TEXT)
        except ExportError as exc:
            QMessageBox.critical(self, "导出失败", f"{exc}\n\n请换个位置或关闭占用该文件的程序后重试。")
            return
        self.ctx.db.add_audit("export_audit", user_id=self.ctx.session.user_id, target=path,
                              detail=f"{len(rows)} 条")
        QMessageBox.information(self, "导出完成", f"已导出 {len(rows)} 条到：\n{path}")
        self.refresh_audit()

    # ------------------------------------------------------------ 运行日志
    def _build_runtime_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        bar = QHBoxLayout()
        self.log_level = QComboBox()
        self.log_level.addItem("全部级别", None)
        for level, text in (("INFO", "信息及以上"), ("WARNING", "警告及以上"), ("ERROR", "仅错误")):
            self.log_level.addItem(text, level)
        self.log_since = _date_edit(QDate.currentDate().addDays(-7))
        self.log_until = _date_edit(QDate.currentDate())
        self.log_keyword = QLineEdit()
        self.log_keyword.setPlaceholderText("搜索模块 / 内容，如 pipeline、异常")
        self.log_keyword.returnPressed.connect(self.refresh_runtime)
        search = QPushButton("查询")
        search.clicked.connect(self.refresh_runtime)
        export = QPushButton("导出 CSV")
        export.setProperty("kind", "ghost")
        export.clicked.connect(self.export_runtime)
        open_dir = QPushButton("打开日志文件夹")
        open_dir.setProperty("kind", "ghost")
        open_dir.clicked.connect(self.open_log_dir)
        for label, widget in (("级别", self.log_level), ("从", self.log_since),
                              ("到", self.log_until)):
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addWidget(self.log_keyword, 1)
        for b in (search, export, open_dir):
            bar.addWidget(b)
        lay.addLayout(bar)
        self.log_count = QLabel()
        lay.addWidget(self.log_count)
        self.log_table = make_table(["时间", "级别", "模块", "内容"], stretch_col=3)
        self.log_table.itemSelectionChanged.connect(self._show_log_detail)
        lay.addWidget(self.log_table, 3)
        self.log_detail = QPlainTextEdit()
        self.log_detail.setReadOnly(True)
        self.log_detail.setPlaceholderText("选中一条日志，在这里查看完整内容（含异常堆栈）")
        lay.addWidget(self.log_detail, 1)
        self._log_entries: list = []
        return page

    @property
    def log_dir(self) -> Path:
        """运行日志所在目录：``<data_dir>/logs``。"""
        return self.ctx.data_dir / "logs"

    def _log_filters(self) -> dict:
        return {
            "min_level": self.log_level.currentData(),
            "since": self.log_since.date().toString("yyyy-MM-dd"),
            "until": self.log_until.date().toString("yyyy-MM-dd"),
            "keyword": self.log_keyword.text().strip() or None,
        }

    def refresh_runtime(self) -> None:
        """按当前筛选条件读取运行日志文件。"""
        from ..logger import read_log_entries

        if not self._check_admin("log_view"):
            return
        self._log_entries = read_log_entries(self.log_dir, **self._log_filters(),
                                             limit=LOG_TABLE_LIMIT)
        self.log_table.setRowCount(len(self._log_entries))
        for i, e in enumerate(self._log_entries):
            first_line = e.message.splitlines()[0] if e.message else ""
            set_row(self.log_table, i, [e.time, e.level, e.source, first_line],
                    colors={1: LOG_LEVEL_COLOR[e.level]} if e.level in LOG_LEVEL_COLOR else None)
        self.log_detail.clear()
        more = "（只显示最近 1000 条，导出不受限）" if len(self._log_entries) >= LOG_TABLE_LIMIT else ""
        self.log_count.setText(f"共 {len(self._log_entries)} 条{more} · 日志目录：{self.log_dir}")

    def _show_log_detail(self) -> None:
        row = self.log_table.currentRow()
        if 0 <= row < len(self._log_entries):
            e = self._log_entries[row]
            self.log_detail.setPlainText(f"{e.time}  {e.level}  {e.source}\n\n{e.message}")

    def export_runtime(self) -> None:
        """把当前筛选结果（不限条数）导出为 CSV。"""
        from ..exporter import default_export_name
        from ..logger import export_log_entries, read_log_entries

        if not self._check_admin("log_export"):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出运行日志", str(self._export_dir() / default_export_name("运行日志", "csv")),
            "CSV (*.csv)")
        if not path:
            return
        entries = read_log_entries(self.log_dir, **self._log_filters(), limit=None)
        try:
            export_log_entries(entries, path)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", f"无法写入 {path}：{exc.strerror or exc}\n\n"
                                 "请换个位置或关闭占用该文件的程序后重试。")
            return
        self.ctx.db.add_audit("export_log", user_id=self.ctx.session.user_id, target=path,
                              detail=f"{len(entries)} 条")
        QMessageBox.information(self, "导出完成", f"已导出 {len(entries)} 条到：\n{path}")

    def open_log_dir(self) -> None:
        """用系统文件管理器打开日志目录。"""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.log_dir)))

    # ------------------------------------------------------------ 公共
    def _export_dir(self) -> Path:
        """导出默认目录（config.export.out_dir）。"""
        from ..config import DATA_ROOT, resolve_path

        out = resolve_path(self.ctx.config["export"]["out_dir"], DATA_ROOT)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def refresh(self) -> None:
        """进入页面时刷新两个页签。"""
        if not self._check_admin("audit_view"):
            return
        self._fill_audit_choices()
        self.refresh_audit()
        self.refresh_runtime()


__all__ = ["StatisticsView", "RulesView", "UsersView", "AuditLogView", "os"]
