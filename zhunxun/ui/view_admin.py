"""统计报表、规则配置、用户管理、审计日志（含备份恢复）。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import viz
from ..auth import AuthError
from .common import (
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
        return True

    def add_rule(self) -> None:
        if not self._require_admin("rule_create"):
            return
        dialog = RuleDialog(self, background=self._background())
        while dialog.exec():
            if self._save(dialog, None):
                break

    def edit_rule(self) -> None:
        if not self._require_admin("rule_update"):
            return
        rid = selected_key(self.table)
        row = self.ctx.db.get_rule(int(rid)) if rid is not None else None
        if row is None:
            return
        dialog = RuleDialog(self, rule=self._rule_dict(row), background=self._background())
        while dialog.exec():
            if self._save(dialog, int(rid)):
                break

    def delete_rule(self) -> None:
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

    def import_json(self) -> None:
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
        QMessageBox.information(self, "导入完成", f"已导入/更新 {len(ids)} 条规则。")

    def export_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出规则", "rules_export.json",
                                              "JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(self.ctx.db.rules_as_dicts(), ensure_ascii=False,
                                             indent=2), encoding="utf-8")
            QMessageBox.information(self, "导出完成", f"已保存到 {path}")


# ===================================================================== 用户
class UsersView(QWidget):
    """用户管理：账号与备份恢复；审计日志已拆成独立页面。"""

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
        try:
            self.ctx.auth.require_admin(self.ctx.token, action="db_backup")
        except AuthError as exc:
            QMessageBox.warning(self, "没有权限", str(exc))
            return
        default = self.ctx.data_dir / "backups" / f"zhunxun_{datetime.now():%Y%m%d_%H%M%S}.db"
        default.parent.mkdir(parents=True, exist_ok=True)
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
        try:
            self.ctx.auth.require_admin(self.ctx.token, action="db_restore")
        except AuthError as exc:
            QMessageBox.warning(self, "没有权限", str(exc))
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择备份文件",
                                              str(self.ctx.data_dir / "backups"), "SQLite (*.db)")
        if not path:
            return
        if QMessageBox.warning(self, "确认恢复", "恢复会覆盖当前全部数据（恢复前会自动再备份一次）。继续？",
                               QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        safety = self.ctx.data_dir / "backups" / f"before_restore_{datetime.now():%Y%m%d_%H%M%S}.db"
        try:
            self.ctx.db.backup(safety)
            self.ctx.db.restore_from(path)
        except Exception as exc:
            QMessageBox.critical(self, "恢复失败", str(exc))
            return
        self.ctx.db.add_audit("db_restore", user_id=self.ctx.session.user_id, target=path,
                              detail=f"恢复前备份：{safety}")
        self.refresh()
        QMessageBox.information(self, "恢复完成",
                                f"事件 {self.ctx.db.count('events')} 条，"
                                f"证据 {self.ctx.db.count('evidence')} 条。\n"
                                f"恢复前的数据已另存为：{safety.name}")


# ===================================================================== 审计日志
class AuditLogView(QWidget):
    """独立审计日志页：登录、越权、规则/账号变更、导出与备份都可查。"""

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        header = QHBoxLayout()
        header.addWidget(page_title("审计日志", "登录、越权尝试、账号/规则变更与备份都会留痕"))
        header.addStretch()
        refresh = QPushButton("刷新")
        refresh.setProperty("kind", "ghost")
        refresh.clicked.connect(self.refresh)
        header.addWidget(refresh)
        layout.addLayout(header)
        self.table = make_table(["ID", "时间", "用户", "操作", "对象", "详情"], stretch_col=5)
        layout.addWidget(self.table, 1)
        self.refresh()

    def refresh(self) -> None:
        try:
            self.ctx.auth.require_admin(self.ctx.token, action="audit_view")
        except AuthError as exc:
            QMessageBox.warning(self, "没有权限", str(exc))
            return
        rows = self.ctx.db.list_audit(500)
        self.table.setRowCount(len(rows))
        for i, a in enumerate(rows):
            set_row(self.table, i, [
                a["id"], a["created_at"], a["username"] or "-",
                a["action"], a["target"] or "", a["detail"] or "",
            ])


__all__ = ["StatisticsView", "RulesView", "UsersView", "AuditLogView", "os"]
