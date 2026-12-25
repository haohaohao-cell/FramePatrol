"""在视频帧上标定和预览归一化的多边形区域。"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

Polygon = list[tuple[float, float]]


def has_area(points: Polygon) -> bool:
    """多边形是否至少 3 个点且面积不为 0（画成一条线的区域无效）。"""
    return len(points) >= 3 and cv2.contourArea(np.asarray(points, dtype=np.float32)) > 1e-6


class RoiCanvas(QWidget):
    """显示背景帧并编辑/展示若干归一化多边形。

    * ``editable=True`` 时：左键空白处加点，左键拖动顶点，右键顶点删除。
    * ``overlays``：只读展示的规则区域 [(名称, 多边形, 颜色, 已选)]。
    """

    changed = Signal()

    HANDLE = 6.0

    def __init__(self, *, editable: bool = True) -> None:
        super().__init__()
        self.editable = editable
        self._pixmap: QPixmap | None = None
        self.points: Polygon = []
        self.overlays: list[tuple[str, Polygon, str, bool]] = []
        self._drag_index: int | None = None
        self._freehand = False
        self._stroke: list[QPointF] | None = None
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    # ------------------------------------------------------------ 数据
    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        """设置标定背景（一般是视频首帧）。"""
        self._pixmap = pixmap if pixmap and not pixmap.isNull() else None
        self.update()

    def pixmap(self) -> QPixmap | None:
        """当前背景图。"""
        return self._pixmap

    def set_freehand(self, enabled: bool) -> None:
        """切换绘制方式：逐点点击 / 按住鼠标自由描边。"""
        self._freehand = enabled
        self._drag_index = None
        self._stroke = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def set_polygon(self, points: Polygon) -> None:
        """载入已有区域（0~1 归一化坐标）进行编辑。"""
        self.points = [(float(x), float(y)) for x, y in points]
        self.update()

    def polygon(self) -> Polygon:
        """返回当前区域顶点（0~1 归一化坐标，保留 4 位小数），与画面分辨率无关。"""
        return [(round(x, 4), round(y, 4)) for x, y in self.points]

    def clear_points(self) -> None:
        """清空当前绘制的区域。"""
        self.points = []
        self.changed.emit()
        self.update()

    def set_overlays(self, overlays: list[tuple[str, Polygon, str, bool]]) -> None:
        """设置只读叠加显示的区域：(名称, 顶点, 颜色, 是否勾选)，导入页用来预览各规则区域。"""
        self.overlays = overlays
        self.update()

    # ------------------------------------------------------------ 几何
    def _image_rect(self) -> QRectF:
        """背景图在控件中的实际显示区域（保持宽高比居中）。"""
        if self._pixmap is None:
            w, h = 16.0, 9.0
        else:
            w, h = float(self._pixmap.width()), float(self._pixmap.height())
        scale = min(self.width() / w, self.height() / h)
        dw, dh = w * scale, h * scale
        return QRectF((self.width() - dw) / 2, (self.height() - dh) / 2, dw, dh)

    def _to_widget(self, p: tuple[float, float]) -> QPointF:
        r = self._image_rect()
        return QPointF(r.x() + p[0] * r.width(), r.y() + p[1] * r.height())

    def _to_norm(self, pos: QPointF) -> tuple[float, float]:
        r = self._image_rect()
        x = (pos.x() - r.x()) / r.width()
        y = (pos.y() - r.y()) / r.height()
        return (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))

    def _hit(self, pos: QPointF) -> int | None:
        for i, p in enumerate(self.points):
            q = self._to_widget(p)
            if abs(q.x() - pos.x()) <= self.HANDLE + 2 and abs(q.y() - pos.y()) <= self.HANDLE + 2:
                return i
        return None

    # ------------------------------------------------------------ 鼠标
    def mousePressEvent(self, event) -> None:  # noqa: N802
        """左键：加点或开始拖动/描边；右键：删除最近的顶点。"""
        if not self.editable:
            return
        pos = event.position()
        if self._freehand:
            if event.button() == Qt.LeftButton and self._image_rect().contains(pos):
                self._stroke = [pos]
                self.update()
            return
        idx = self._hit(pos)
        if event.button() == Qt.RightButton and idx is not None:
            self.points.pop(idx)
            self.changed.emit()
            self.update()
            return
        if event.button() == Qt.LeftButton:
            if idx is not None:
                self._drag_index = idx
            elif self._image_rect().contains(pos):
                self.points.append(self._to_norm(pos))
                self._drag_index = len(self.points) - 1
                self.changed.emit()
                self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        """拖动顶点或记录自由描边轨迹。"""
        if self._stroke is not None:
            pos = self._to_widget(self._to_norm(event.position()))
            delta = pos - self._stroke[-1]
            if delta.manhattanLength() >= 4:
                self._stroke.append(pos)
                self.update()
        elif self._drag_index is not None:
            self.points[self._drag_index] = self._to_norm(event.position())
            self.changed.emit()
            self.update()
        elif self.editable and not self._freehand:
            self.setCursor(Qt.SizeAllCursor if self._hit(event.position()) is not None
                           else Qt.CrossCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        """结束拖动；自由描边时把轨迹简化成多边形。"""
        if event.button() != Qt.LeftButton:
            return
        self._drag_index = None
        if self._stroke is None:
            return
        self._stroke.append(self._to_widget(self._to_norm(event.position())))
        contour = np.asarray([(p.x(), p.y()) for p in self._stroke], dtype=np.float32)
        outline = cv2.approxPolyDP(contour, epsilon=2.0, closed=True).reshape(-1, 2)
        points = [self._to_norm(QPointF(float(x), float(y))) for x, y in outline]
        self._stroke = None
        if has_area(points):
            self.points = points
            self.changed.emit()
        self.update()

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:  # noqa: N802
        """绘制背景、叠加区域和正在编辑的多边形。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#1f2d3d"))
        rect = self._image_rect()
        if self._pixmap is not None:
            painter.drawPixmap(rect.toRect(), self._pixmap)
        else:
            painter.setPen(QColor("#8aa0b6"))
            painter.drawText(self.rect(), Qt.AlignCenter, "选择视频后显示首帧")

        for name, poly, color, checked in self.overlays:
            self._draw_polygon(painter, poly, QColor(color if checked else "#a6b0ba"),
                               label=name, dashed=not checked)

        if self._stroke is not None:
            painter.setPen(QPen(QColor("#2ecc71"), 2))
            painter.drawPolyline(QPolygonF(self._stroke))
        elif self.points:
            self._draw_polygon(painter, self.points, QColor("#2ecc71"),
                               handles=self.editable and not self._freehand,
                               closed=len(self.points) >= 3)
        if self.editable:
            hint = "按住左键沿边缘拖动，松开闭合" if self._freehand else "左键加点或拖动顶点，右键删点"
            painter.setPen(QColor(255, 255, 255, 200))
            painter.drawText(QRectF(rect.x() + 8, rect.bottom() - 24, rect.width() - 16, 20),
                             Qt.AlignLeft | Qt.AlignVCenter,
                             f"{hint}  ·  {len(self.points)} 个点")
        painter.end()

    def _draw_polygon(self, painter: QPainter, poly: Polygon, color: QColor, *,
                      label: str = "", handles: bool = False, closed: bool = True,
                      dashed: bool = False) -> None:
        pts = [self._to_widget(p) for p in poly]
        if not pts:
            return
        fill = QColor(color)
        fill.setAlpha(60)
        painter.setPen(QPen(color, 2, Qt.DashLine if dashed else Qt.SolidLine))
        painter.setBrush(QBrush(fill) if closed and not dashed else Qt.NoBrush)
        if closed and len(pts) >= 3:
            painter.drawPolygon(QPolygonF(pts))
        else:
            for a, b in zip(pts, pts[1:]):
                painter.drawLine(a, b)
        if handles:
            painter.setBrush(QBrush(QColor("white")))
            for p in pts:
                painter.drawEllipse(p, self.HANDLE, self.HANDLE)
        if label:
            painter.setPen(color if dashed else QColor("white"))
            painter.drawText(pts[0] + QPointF(4, -6), label)
