"""界面公共部件：应用上下文、中文映射、表格/图片/统计卡片、主题样式。

ui/ 下不直接写 SQL，所有数据都经由 ``ctx.db``（storage.Database）的方法获取。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..auth import AuthManager, Session
from ..storage import Database


@dataclass
class AppContext:
    """各视图共享的运行期对象。"""

    db: Database
    db_path: Path
    config: dict[str, Any]
    auth: AuthManager
    session: Session
    data_dir: Path
    resources_dir: Path
    token: str = ""

    @property
    def is_admin(self) -> bool:
        """当前登录用户是否为管理员（只用于界面显示；权限以服务层校验为准）。"""
        return self.session.is_admin()

    def resolve_data_path(self, rel: str | None) -> Path | None:
        """把数据库里存的相对路径（如证据图）转成绝对路径。"""
        if not rel:
            return None
        path = Path(rel)
        return path if path.is_absolute() else self.data_dir / path


# ---------------------------------------------------------------- 中文映射
SEVERITY_TEXT = {"high": "高", "medium": "中", "low": "低"}
SEVERITY_COLOR = {"high": "#e74c3c", "medium": "#f39c12", "low": "#3498db"}
EVENT_STATUS_TEXT = {"pending": "待复核", "confirmed": "已确认", "false_alarm": "误报"}
EVENT_STATUS_COLOR = {"pending": "#f39c12", "confirmed": "#27ae60", "false_alarm": "#95a5a6"}
VIDEO_STATUS_TEXT = {
    "pending": "待处理",
    "processing": "处理中",
    "done": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}
ROLE_TEXT = {"admin": "管理员", "operator": "值班员"}
# 审计日志里的操作类型 → 中文名（界面显示与导出用；未列出的原样显示）
ACTION_TEXT = {
    "user_login": "登录", "user_logout": "退出登录", "login_failed": "登录失败",
    "user_register": "自助注册", "user_create": "新增用户", "user_change_password": "修改密码",
    "user_set_status_active": "启用账号", "user_set_status_disabled": "停用账号",
    "permission_denied": "越权被拒",
    "rule_create": "新增规则", "rule_update": "修改规则", "rule_delete": "删除规则",
    "rule_import": "导入规则",
    "video_import": "导入视频", "video_processed": "分析完成", "video_delete": "删除视频",
    "event_review": "人工复核",
    "export_csv": "导出事件 CSV", "export_html": "生成巡检报告",
    "export_audit": "导出审计日志", "export_log": "导出运行日志",
    "db_backup": "备份数据库", "db_restore": "恢复数据库",
}
EVENT_TYPE_TEXT = {"passage_blocked": "消防通道占用", "loitering": "人员滞留"}


def fmt_ts(seconds: float | None) -> str:
    """秒 → mm:ss.s"""
    if seconds is None:
        return "-"
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(seconds, 60)
    return f"{int(minutes):02d}:{sec:04.1f}"


def fmt_duration(seconds: float | None) -> str:
    """把秒数格式化为“1:05:30”或“05:30”，无效值显示“-”。"""
    if seconds is None or seconds < 0:
        return "-"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} 秒"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} 分 {sec} 秒"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 时 {minutes} 分"


# ---------------------------------------------------------------- 表格
def make_table(headers: Sequence[str], *, stretch_col: int | None = None) -> QTableWidget:
    """创建统一样式的只读表格：整行选中、隔行变色；``stretch_col`` 指定自动拉伸的列。"""
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeToContents)
    if stretch_col is not None:
        header.setSectionResizeMode(stretch_col, QHeaderView.Stretch)
    else:
        header.setStretchLastSection(True)
    return table


def set_row(table: QTableWidget, row: int, values: Sequence[Any], *,
            colors: dict[int, str] | None = None, key: Any = None) -> None:
    """写一行；第 0 列的 UserRole 存主键，方便取选中行。"""
    for col, value in enumerate(values):
        item = QTableWidgetItem("" if value is None else str(value))
        item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignLeft if col == 0 else Qt.AlignCenter))
        if colors and col in colors:
            item.setForeground(QColor(colors[col]))
        if col == 0 and key is not None:
            item.setData(Qt.UserRole, key)
        table.setItem(row, col, item)


def selected_key(table: QTableWidget) -> Any:
    """取表格当前选中行的主键（set_row 时存在第 0 列），未选中返回 None。"""
    row = table.currentRow()
    if row < 0:
        return None
    item = table.item(row, 0)
    return item.data(Qt.UserRole) if item else None


# ---------------------------------------------------------------- 图片
def bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    """把 OpenCV 的 BGR 图像转成 Qt 可显示的 QPixmap。"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(image)


def read_first_frame(video_path: str | Path) -> tuple[np.ndarray | None, dict[str, Any]]:
    """读取视频元数据与第一帧；打不开返回 (None, {})。"""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None, {}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": fps,
            "frames": frames,
            "duration": frames / fps if fps > 0 else 0.0,
        }
        ok, frame = cap.read()
        return (frame if ok else None), info
    finally:
        cap.release()


class ImageLabel(QLabel):
    """按比例缩放显示图片的标签。"""

    def __init__(self, placeholder: str = "暂无图片") -> None:
        super().__init__(placeholder)
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setObjectName("imageBox")
        self._placeholder = placeholder

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        """设置要显示的图片（按控件大小等比缩放），None 显示占位文字。"""
        self._pixmap = pixmap if pixmap and not pixmap.isNull() else None
        if self._pixmap is None:
            self.clear()
            self.setText(self._placeholder)
        self._rescale()

    def set_path(self, path: Path | None) -> None:
        """从文件加载图片显示；文件不存在时显示占位文字。"""
        self.set_pixmap(QPixmap(str(path)) if path and path.exists() else None)

    def resizeEvent(self, event) -> None:  # noqa: N802
        """控件尺寸变化时重新缩放图片。"""
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class StatCard(QFrame):
    """统计数字卡片。"""

    def __init__(self, title: str, color: str = "#3498db") -> None:
        super().__init__()
        self.setObjectName("statCard")
        self.setStyleSheet(f"#statCard {{ border-left: 5px solid {color}; }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        self.value_label = QLabel("0")
        self.value_label.setStyleSheet(f"font-size: 28px; font-weight: bold; color: {color};")
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("color: #7f8c8d; font-size: 13px;")
        layout.addWidget(self.value_label)
        layout.addWidget(self.title_label)

    def set_value(self, value: Any) -> None:
        """更新卡片上的数字。"""
        self.value_label.setText(str(value))


def page_title(text: str, subtitle: str = "") -> QLabel:
    """生成页面顶部的大标题 + 灰色副标题。"""
    label = QLabel(f"<span style='font-size:22px;font-weight:bold;color:#2c3e50'>{text}</span>"
                   + (f"<br><span style='color:#7f8c8d'>{subtitle}</span>" if subtitle else ""))
    label.setTextFormat(Qt.RichText)
    return label


def apply_light_theme(app) -> None:
    """固定浅色主题：Windows 深色模式下 Qt 会给出白色文字的调色板，
    与本程序的白色输入框叠在一起会"看不见字"，所以统一用 Fusion + 浅色调色板。"""
    from PySide6.QtGui import QPalette

    app.setStyle("Fusion")
    pal = QPalette()
    colors = {
        QPalette.Window: "#f4f6f9", QPalette.WindowText: "#2c3e50",
        QPalette.Base: "#ffffff", QPalette.AlternateBase: "#f8fafc",
        QPalette.Text: "#2c3e50", QPalette.Button: "#ffffff",
        QPalette.ButtonText: "#2c3e50", QPalette.ToolTipBase: "#ffffff",
        QPalette.ToolTipText: "#2c3e50", QPalette.Highlight: "#3498db",
        QPalette.HighlightedText: "#ffffff", QPalette.PlaceholderText: "#95a5a6",
        QPalette.BrightText: "#e74c3c", QPalette.Link: "#2e86c1",
    }
    for role, color in colors.items():
        pal.setColor(role, QColor(color))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor("#95a5a6"))
    app.setPalette(pal)
    app.setStyleSheet(APP_QSS)


APP_QSS = """
QWidget { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 13px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit, QListWidget,
QTableWidget, QComboBox QAbstractItemView { color: #2c3e50; }
QMainWindow, #contentArea { background: #f4f6f9; }
#navBar { background: #1f2d3d; }
#navTitle { color: white; font-size: 18px; font-weight: bold; padding: 18px 12px 6px 16px; }
#navSub { color: #8aa0b6; padding: 0 16px 14px 16px; font-size: 11px; }
#navList { background: transparent; color: #c8d3de; border: none; font-size: 14px; outline: 0; }
#navList::item { padding: 12px 18px; }
#navList::item:selected { background: #3498db; color: white; }
#navList::item:hover:!selected { background: #2a3b4f; }
#navUser { color: #c8d3de; padding: 10px 16px; }
QPushButton { background: #3498db; color: white; border: none; border-radius: 4px;
              padding: 7px 16px; }
QPushButton:hover { background: #2e86c1; }
QPushButton:disabled { background: #bdc3c7; }
QPushButton[kind="danger"] { background: #e74c3c; }
QPushButton[kind="danger"]:hover { background: #c0392b; }
QPushButton[kind="success"] { background: #27ae60; }
QPushButton[kind="success"]:hover { background: #1e8449; }
QPushButton[kind="ghost"] { background: white; color: #2c3e50; border: 1px solid #d0d7de; }
QPushButton[kind="ghost"]:hover { background: #ecf0f1; }
QTableWidget { background: white; border: 1px solid #dfe4ea; gridline-color: #eef1f4;
               alternate-background-color: #f8fafc; selection-background-color: #d6eaf8;
               selection-color: #2c3e50; }
QHeaderView::section { background: #eef2f6; color: #2c3e50; padding: 6px; border: none;
                       border-bottom: 1px solid #dfe4ea; font-weight: bold; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {
    background: white; border: 1px solid #d0d7de; border-radius: 4px; padding: 5px; }
QLineEdit:focus, QComboBox:focus { border: 1px solid #3498db; }
QProgressBar { border: 1px solid #d0d7de; border-radius: 4px; background: white;
               text-align: center; height: 20px; }
QProgressBar::chunk { background: #3498db; border-radius: 3px; }
#statCard, #panel { background: white; border-radius: 6px; border: 1px solid #e3e8ee; }
#imageBox { background: #1f2d3d; color: #8aa0b6; border-radius: 6px; }
QGroupBox { background: white; border: 1px solid #e3e8ee; border-radius: 6px;
            margin-top: 14px; padding-top: 10px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #2c3e50; }
QTabWidget::pane { border: 1px solid #e3e8ee; background: white; }
QTabBar::tab { padding: 8px 18px; background: #eef2f6; }
QTabBar::tab:selected { background: white; font-weight: bold; }
"""
