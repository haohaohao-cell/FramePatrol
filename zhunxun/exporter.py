"""CSV 明细与 HTML 巡检报告导出。

* CSV 用 ``utf-8-sig``，Excel 直接打开不乱码。
* HTML 是**单文件**：图表与证据缩略图都以 base64 内嵌，拷到任何电脑都能打开。
* 写出采用「临时文件 + os.replace」，目录只读/磁盘满时抛 :class:`ExportError`，
  不会留下半个文件。
"""

from __future__ import annotations

import base64
import csv
import html
import io
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .storage import Database

SEVERITY_TEXT = {"high": "高", "medium": "中", "low": "低"}
STATUS_TEXT = {"pending": "待复核", "confirmed": "已确认", "false_alarm": "误报"}
TYPE_TEXT = {"passage_blocked": "通道占用", "loitering": "人员滞留"}

CSV_HEADERS = ["事件ID", "视频ID", "视频文件", "点位", "规则", "事件类型", "开始(秒)", "结束(秒)",
               "持续(秒)", "严重等级", "平均置信度", "复核状态", "证据图"]


class ExportError(RuntimeError):
    """导出失败（目录不可写、磁盘满等），界面可提示后重试。"""


def _atomic_write(path: Path, data: bytes) -> Path:
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".export_", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    except OSError as exc:
        raise ExportError(f"无法写入 {path}：{exc.strerror or exc}") from exc
    return path


def _evidence_rel(db: Database, event_id: int) -> str:
    rows = db.list_evidence(event_id)
    return rows[0]["thumb_path"] if rows else ""


def export_csv(db: Database, path: str | Path, *, video_id: int | None = None,
               status: str | None = None) -> Path:
    events = db.query_events(video_id=video_id, status=status)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_HEADERS)
    for e in events:
        writer.writerow([
            e["id"], e["video_id"], Path(e["video_path"] or "").name, e["site_name"] or "",
            e["rule_name"] or "", TYPE_TEXT.get(e["event_type"], e["event_type"] or ""),
            f"{e['start_ts'] or 0:.1f}", f"{e['end_ts'] or 0:.1f}", f"{e['duration'] or 0:.1f}",
            SEVERITY_TEXT.get(e["severity"], e["severity"] or ""),
            f"{e['conf_avg'] or 0:.3f}", STATUS_TEXT.get(e["status"], e["status"] or ""),
            _evidence_rel(db, e["id"]),
        ])
    return _atomic_write(Path(path), buf.getvalue().encode("utf-8-sig"))


def _thumb_b64(path: Path, width: int = 420) -> str:
    """读取证据图并缩小，兼容中文路径（np.fromfile + imdecode）。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return ""
    if img is None:
        return ""
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""


def _fmt_ts(sec: float | None) -> str:
    sec = max(0.0, float(sec or 0))
    m, s = divmod(sec, 60)
    return f"{int(m):02d}:{s:04.1f}"


def build_html(db: Database, data_dir: str | Path, *, title: str = "巡检报告",
               video_id: int | None = None, operator: str = "",
               include_false_alarm: bool = True) -> str:
    from . import viz

    data_dir = Path(data_dir)
    stats = db.event_stats()
    videos = [v for v in db.list_videos() if video_id is None or v["id"] == video_id]
    esc = html.escape

    cards = [
        ("巡检视频", f"{len(videos)} 段", "#3498db"),
        ("视频总时长", f"{sum((v['duration'] or 0) for v in videos) / 60:.1f} 分钟", "#9b59b6"),
        ("告警事件", f"{sum(v['event_count'] for v in videos)} 条", "#e74c3c"),
        ("待复核", f"{stats['pending']} 条", "#f39c12"),
        ("误报率（已复核）", f"{stats['false_alarm_rate'] * 100:.1f}%", "#27ae60"),
    ]
    card_html = "".join(
        f"<div class='card' style='border-left-color:{c}'><div class='v' style='color:{c}'>"
        f"{esc(v)}</div><div class='t'>{esc(t)}</div></div>" for t, v, c in cards)

    sections = []
    for v in videos:
        events = [dict(e) for e in db.query_events(video_id=v["id"])]
        if not include_false_alarm:
            events = [e for e in events if e["status"] != "false_alarm"]
        timeline = viz.timeline_png_base64(events, float(v["duration"] or 0),
                                           f"事件时间轴 · {Path(v['path']).name}")
        rows = []
        for e in events:
            rel = _evidence_rel(db, e["id"])
            img = _thumb_b64(data_dir / rel) if rel else ""
            img_html = f"<img src='data:image/jpeg;base64,{img}'>" if img else "<i>无证据图</i>"
            sev = e["severity"] or ""
            rows.append(
                f"<tr><td>#{e['id']}</td><td>{esc(e['rule_name'] or '-')}<br>"
                f"<small>{esc(TYPE_TEXT.get(e['event_type'], e['event_type'] or ''))}</small></td>"
                f"<td>{_fmt_ts(e['start_ts'])} – {_fmt_ts(e['end_ts'])}<br>"
                f"<small>持续 {e['duration'] or 0:.1f} 秒</small></td>"
                f"<td><span class='sev {esc(sev)}'>{SEVERITY_TEXT.get(sev, sev)}</span></td>"
                f"<td>{(e['conf_avg'] or 0):.2f}</td>"
                f"<td><span class='st {esc(e['status'])}'>"
                f"{STATUS_TEXT.get(e['status'], e['status'])}</span></td>"
                f"<td class='ev'>{img_html}</td></tr>")
        table = ("<table><tr><th>编号</th><th>规则</th><th>时间</th><th>等级</th><th>置信度</th>"
                 "<th>复核</th><th>证据</th></tr>" + "".join(rows) + "</table>"
                 if rows else "<p class='none'>本段视频未发现告警事件。</p>")
        meta = (f"{v['width']}×{v['height']} · {v['fps'] or 0:.1f} fps · "
                f"{_fmt_ts(v['duration'])} · 点位：{esc(v['site_name'] or '未分配')} · "
                f"导入：{esc(v['imported_at'] or '')}")
        sections.append(
            f"<section><h2>视频 #{v['id']}：{esc(Path(v['path']).name)}</h2>"
            f"<p class='meta'>{meta}</p>"
            f"<img class='chart' src='data:image/png;base64,{timeline}'>{table}</section>")

    dashboard = viz.dashboard_png_base64(stats)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{esc(title)}</title>
<style>
body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;background:#f4f6f9;margin:0;color:#2c3e50}}
header{{background:linear-gradient(120deg,#1f2d3d,#2e86c1);color:#fff;padding:28px 48px}}
header h1{{margin:0 0 6px;font-size:28px}} header p{{margin:0;opacity:.85}}
main{{max-width:1180px;margin:0 auto;padding:24px}}
.cards{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:20px}}
.card{{flex:1;min-width:170px;background:#fff;border-radius:8px;padding:14px 18px;border-left:5px solid;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
.card .v{{font-size:24px;font-weight:bold}} .card .t{{color:#7f8c8d;font-size:13px}}
section{{background:#fff;border-radius:8px;padding:18px 22px;margin-bottom:20px;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
h2{{font-size:18px;margin:0 0 6px}} .meta{{color:#7f8c8d;margin:0 0 12px;font-size:13px}}
.chart{{width:100%;margin:6px 0 12px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th{{background:#eef2f6;text-align:left;padding:8px}} td{{padding:8px;border-bottom:1px solid #eef1f4;vertical-align:top}}
td.ev img{{width:300px;border-radius:4px}} small{{color:#7f8c8d}}
.sev,.st{{padding:2px 8px;border-radius:10px;color:#fff;font-size:12px}}
.sev.high{{background:#e74c3c}} .sev.medium{{background:#f39c12}} .sev.low{{background:#3498db}}
.st.pending{{background:#f39c12}} .st.confirmed{{background:#27ae60}} .st.false_alarm{{background:#95a5a6}}
.none{{color:#27ae60}} footer{{text-align:center;color:#95a5a6;font-size:12px;padding:20px}}
@media print{{body{{background:#fff}} section{{box-shadow:none;page-break-inside:avoid}}}}
</style></head><body>
<header><h1>{esc(title)}</h1><p>帧巡 FramePatrol · 生成时间 {now}{(' · 操作员 ' + esc(operator)) if operator else ''}</p></header>
<main><div class="cards">{card_html}</div>
<section><h2>总体统计</h2><img class="chart" src="data:image/png;base64,{dashboard}"></section>
{''.join(sections)}
</main><footer>本报告由帧巡离线生成；所有分析均在本机完成，未上传任何视频数据。</footer></body></html>"""


def export_html(db: Database, data_dir: str | Path, path: str | Path, **kwargs: Any) -> Path:
    content = build_html(db, data_dir, **kwargs)
    return _atomic_write(Path(path), content.encode("utf-8"))


def default_export_name(kind: str, ext: str) -> str:
    return f"帧巡_{kind}_{datetime.now():%Y%m%d_%H%M%S}.{ext}"
