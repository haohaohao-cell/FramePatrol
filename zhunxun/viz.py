"""统计图表：统计页（嵌入 Qt）与 HTML 报告（base64 PNG）共用同一套绘图函数。"""

from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib

matplotlib.use("Agg", force=False)
from matplotlib import rcParams  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
                               "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

PALETTE = ["#3498db", "#e74c3c", "#f39c12", "#27ae60", "#9b59b6", "#1abc9c", "#34495e"]
SEVERITY_LABEL = {"high": "高", "medium": "中", "low": "低", "unknown": "未知"}
SEVERITY_COLOR = {"high": "#e74c3c", "medium": "#f39c12", "low": "#3498db", "unknown": "#95a5a6"}


def _empty(ax, text: str = "暂无数据") -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", color="#95a5a6", fontsize=12,
            transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", color="#2c3e50", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_by_type(ax, stats: dict[str, Any]) -> None:
    """在 ax 上画“按规则统计”横向柱状图。"""
    rows = stats.get("by_type") or []
    _style(ax, "按规则统计")
    if not rows:
        _empty(ax)
        return
    names = [r["name"] for r in rows][::-1]
    values = [r["n"] for r in rows][::-1]
    bars = ax.barh(names, values, color=PALETTE[0])
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xlabel("事件数")


def draw_by_severity(ax, stats: dict[str, Any]) -> None:
    """在 ax 上画“严重等级”环形图。"""
    data = {k: v for k, v in (stats.get("by_severity") or {}).items() if v}
    _style(ax, "严重等级")
    if not data:
        _empty(ax)
        return
    order = [k for k in ("high", "medium", "low", "unknown") if k in data]
    ax.pie([data[k] for k in order], labels=[SEVERITY_LABEL[k] for k in order],
           colors=[SEVERITY_COLOR[k] for k in order], autopct="%1.0f%%", startangle=90,
           wedgeprops={"width": 0.45, "edgecolor": "white"}, textprops={"fontsize": 10})
    ax.axis("equal")


def draw_review(ax, stats: dict[str, Any]) -> None:
    """在 ax 上画“复核状态”环形图（待复核 / 已确认 / 误报）。"""
    _style(ax, "复核状态")
    parts = [("待复核", stats.get("pending", 0), "#f39c12"),
             ("已确认", stats.get("confirmed", 0), "#27ae60"),
             ("误报", stats.get("false_alarm", 0), "#95a5a6")]
    parts = [p for p in parts if p[1]]
    if not parts:
        _empty(ax)
        return
    ax.pie([p[1] for p in parts], labels=[p[0] for p in parts], colors=[p[2] for p in parts],
           autopct="%1.0f%%", startangle=90,
           wedgeprops={"width": 0.45, "edgecolor": "white"}, textprops={"fontsize": 10})
    ax.axis("equal")


def draw_by_site(ax, stats: dict[str, Any]) -> None:
    """在 ax 上画“按点位统计”柱状图。"""
    rows = stats.get("by_site") or []
    _style(ax, "按点位统计")
    if not rows:
        _empty(ax)
        return
    names = [r["name"] for r in rows]
    values = [r["n"] for r in rows]
    bars = ax.bar(names, values, color=PALETTE[: len(names)] or PALETTE[0])
    ax.bar_label(bars, padding=2, fontsize=9)
    ax.set_ylabel("事件数")
    ax.tick_params(axis="x", labelrotation=20)


def draw_dashboard(fig: Figure, stats: dict[str, Any]) -> None:
    """2×2 仪表盘。"""
    fig.clear()
    axes = fig.subplots(2, 2)
    draw_by_type(axes[0][0], stats)
    draw_by_severity(axes[0][1], stats)
    draw_by_site(axes[1][0], stats)
    draw_review(axes[1][1], stats)
    fig.tight_layout(pad=2.0)


def draw_timeline(ax, events: list[dict[str, Any]], duration: float, title: str = "") -> None:
    """单段视频的事件时间轴（甘特条）。"""
    _style(ax, title or "事件时间轴")
    if not events:
        _empty(ax, "当前范围内无事件")
        return
    names = sorted({e.get("rule_name") or "未知规则" for e in events})
    ypos = {n: i for i, n in enumerate(names)}
    for e in events:
        start = float(e["start_ts"] or 0)
        width = max(float(e["duration"] or 0), duration * 0.004)
        color = SEVERITY_COLOR.get(e.get("severity") or "unknown", "#95a5a6")
        if e.get("status") == "false_alarm":
            color = "#bdc3c7"
        ax.barh(ypos[e.get("rule_name") or "未知规则"], width, left=start, height=0.5, color=color)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(0, max(duration, 1.0))
    ax.set_xlabel("视频时间（秒）")


def figure_to_base64(fig: Figure, dpi: int = 110) -> str:
    """把 matplotlib 图渲染成 PNG 并转成 base64 字符串，供 HTML 内嵌。"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def dashboard_png_base64(stats: dict[str, Any]) -> str:
    """生成统计总览（四张图）的 base64 PNG，HTML 报告用。"""
    fig = Figure(figsize=(11, 7))
    draw_dashboard(fig, stats)
    return figure_to_base64(fig)


def timeline_png_base64(events: list[dict[str, Any]], duration: float, title: str) -> str:
    """生成单个视频的事件时间轴（每条规则一行，事件画成色块）的 base64 PNG。

    Args:
        events: 该视频的事件列表。
        duration: 视频总时长（秒），作为横轴范围。
        title: 图标题。
    """
    rows = max(1, len({e.get("rule_name") for e in events}))
    fig = Figure(figsize=(11, 1.2 + 0.5 * rows))
    draw_timeline(fig.add_subplot(111), events, duration, title)
    fig.tight_layout()
    return figure_to_base64(fig)
