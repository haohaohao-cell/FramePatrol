"""ROI 多边形画布：在视频帧上点击加点、拖动调整、右键删点，坐标归一化到 0~1。"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

Polygon = list[tuple[float, float]]


class RoiCanvas(QWidget):
    """显示背景帧并编辑/展示若干归一化多边形。

    * ``editable=True`` 时：左键空白处加点，左键拖动顶点，右键顶点删除。
    * ``overlays``：只读展示的其它规则区域 [(名称, 多边形, 颜色)]。
    """

    changed = Signal()

    HANDLE = 6.0

    def __init__(self, *, editable: bool = True) -> None:
        super().__init__()
        self.editable = editable
        self._pixmap: QPixmap | None = None
        self.points: Polygon = []
        self.overlays: list[tuple[str, Polygon, str]] = []
        self._drag_index: int | None = None
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    # ------------------------------------------------------------ 数据
    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        self._pixmap = pixmap if pixmap and not pixmap.isNull() else None
        self.update()

    def set_polygon(self, points: Polygon) -> None:
        self.points = [(float(x), float(y)) for x, y in points]
        self.update()

    def polygon(self) -> Polygon:
        return [(round(x, 4), round(y, 4)) for x, y in self.points]

    def clear_points(self) -> None:
        self.points = []
        self.changed.emit()
        self.update()

    def set_overlays(self, overlays: list[tuple[str, Polygon, str]]) -> None:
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
        if not self.editable:
            return
        pos = event.position()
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
        if self._drag_index is not None:
            self.points[self._drag_index] = self._to_norm(event.position())
            self.changed.emit()
            self.update()
        elif self.editable:
            self.setCursor(Qt.SizeAllCursor if self._hit(event.position()) is not None
                           else Qt.CrossCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_index = None

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#1f2d3d"))
        rect = self._image_rect()
        if self._pixmap is not None:
            painter.drawPixmap(rect.toRect(), self._pixmap)
        else:
            painter.setPen(QColor("#8aa0b6"))
            painter.drawText(self.rect(), Qt.AlignCenter, "选择视频后显示首帧")

        for name, poly, color in self.overlays:
            self._draw_polygon(painter, poly, QColor(color), label=name, handles=False)

        if self.points:
            self._draw_polygon(painter, self.points, QColor("#2ecc71"),
                               handles=self.editable, closed=len(self.points) >= 3)
        if self.editable:
            painter.setPen(QColor(255, 255, 255, 200))
            painter.drawText(QRectF(rect.x() + 8, rect.bottom() - 24, rect.width() - 16, 20),
                             Qt.AlignLeft | Qt.AlignVCenter,
                             f"左键加点/拖动  右键删点  已有 {len(self.points)} 个点")
        painter.end()

    def _draw_polygon(self, painter: QPainter, poly: Polygon, color: QColor, *,
                      label: str = "", handles: bool = False, closed: bool = True) -> None:
        pts = [self._to_widget(p) for p in poly]
        if not pts:
            return
        fill = QColor(color)
        fill.setAlpha(60)
        painter.setPen(QPen(color, 2))
        painter.setBrush(QBrush(fill) if closed else Qt.NoBrush)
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
            painter.setPen(QColor("white"))
            painter.drawText(pts[0] + QPointF(4, -6), label)
