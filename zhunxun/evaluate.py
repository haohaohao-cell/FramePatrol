"""事件级评测：把系统输出的告警与人工标注的真实事件对齐，算召回率、精确率、误报。

用法::

    python -m zhunxun.evaluate                       # 11 段双口径离线复算
    python -m zhunxun.evaluate --infer --videos-dir D:\\录像  # 使用原片推理
    python -m zhunxun.evaluate --events-csv 预测.csv  # 复算指定预测

匹配规则（本批每片只有一个通道区域）：

* 同一视频、同一事件类型内匹配；不比较物件类别；
* 主口径 strict：时间交集 / 并集严格大于 0.5，计算最大数量的一对一匹配；
* 对照 overlap：时间只需正重叠，按重叠时长从大到小贪心匹配；
* 每个真实事件最多被一个预测命中，多出来的预测算误报（FP）；
* 与 ``near_miss.csv`` 里“停留不足 8 秒、不该报警”的动作重叠的误报，单独计为“临界误报”，
  便于说明误报的来源。

指标：

* 召回率 = 命中的真实事件 / 真实事件总数
* 精确率 = 命中的预测 / 预测总数
* F1 = 2PR / (P + R)
* 每小时误报 = 误报数 / 视频总时长（小时）
* 起点偏差 = |系统记录的开始时间 − 真实开始时间|（中位数），衡量时间定位准不准
* 估算触发偏移 = 预测开始时间 + 停留阈值 − 标注开始时间。它不是界面实测延迟。
  本评测集的规则均要求连续停留 8 秒。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from statistics import median

from .config import PACKAGE_ROOT

PROJECT_ROOT = PACKAGE_ROOT.parent
EVAL_DIR = PROJECT_ROOT / "eval" / "standard"
DEFAULT_EVENTS = EVAL_DIR / "inputs" / "predictions.csv"
DEFAULT_VIDEOS_DIR = PROJECT_ROOT / "视频内容"


@dataclass(frozen=True)
class Interval:
    """一个事件（真实或预测）。

    Attributes:
        video: 视频文件名（不含目录）。
        event_type: 事件类型，如 ``passage_blocked``。
        start: 开始时间（秒）。
        end: 结束时间（秒）。
        label: 物体名或备注，仅用于报告。
    """

    video: str
    event_type: str
    start: float
    end: float
    label: str = ""

    @property
    def duration(self) -> float:
        """持续时长（秒）。"""
        return max(0.0, self.end - self.start)


def overlap(a: Interval, b: Interval) -> float:
    """两个区间的重叠时长（秒），不重叠为 0。"""
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


@dataclass
class VideoResult:
    """单个视频的评测结果。"""

    video: str
    duration_s: float
    truths: int
    predictions: int
    tp: int
    fn: int
    fp: int
    fp_near_miss: int
    matches: list[dict] = field(default_factory=list)
    missed: list[dict] = field(default_factory=list)
    false_alarms: list[dict] = field(default_factory=list)
    elapsed_s: float | None = None


def temporal_iou(a: Interval, b: Interval) -> Decimal:
    """时间交并比；用十进制秒比较边界，避免刚好 50% 因浮点误差被计入。"""
    a0, a1, b0, b1 = (Decimal(str(x)) for x in (a.start, a.end, b.start, b.end))
    intersection = min(a1, b1) - max(a0, b0)
    if intersection <= 0:
        return Decimal(0)
    return intersection / (max(a1, b1) - min(a0, b0))


def _strict_pairs(truths: Sequence[Interval], preds: Sequence[Interval]) -> list[tuple[int, int]]:
    """按 tIoU 降序遍历有效边，用增广路找最大匹配，不依赖旧版命中对。"""
    neighbours = []
    for t in truths:
        edges = []
        for j, p in enumerate(preds):
            if (p.video, p.event_type) != (t.video, t.event_type) or overlap(t, p) <= 0:
                continue
            score = temporal_iou(t, p)
            if score > Decimal('0.5'):
                edges.append((-score, p.start, p.end, j))
        neighbours.append([edge[-1] for edge in sorted(edges)])
    left, right = {}, {}
    for root in sorted(range(len(truths)), key=lambda i: (truths[i].start, truths[i].end)):
        queue, through, free = deque([root]), {}, None
        while queue and free is None:
            i = queue.popleft()
            for j in neighbours[i]:
                if j in through:
                    continue
                through[j] = i
                if j not in right:
                    free = j
                    break
                queue.append(right[j])
        # 交替换边，使本轮增加一个匹配；失败时不改变已有的配对。
        while free is not None:
            i = through[free]
            previous = left.get(i)
            left[i], right[free] = free, i
            free = previous
    return list(left.items())


def match_events(truths: Sequence[Interval], preds: Sequence[Interval],
                 near_miss: Sequence[Interval] = (), *, mode: str = "strict") -> tuple[list, list, list]:
    """把预测与真实事件一对一配对。

    Args:
        truths: 真实事件。
        preds: 预测事件。
        near_miss: 不该报警的临界动作，仅用于给误报归类。

    Returns:
        ``(matches, missed, false_alarms)``：matches 为 ``(truth, pred)`` 列表；
        missed 为没被命中的真实事件；false_alarms 为 ``(pred, near_miss 或 None)`` 列表。
    """
    if mode == "strict":
        pairs = _strict_pairs(truths, preds)
    elif mode == "overlap":
        ranked = [(-overlap(t, p), i, j) for i, t in enumerate(truths)
                  for j, p in enumerate(preds) if t.video == p.video
                  and t.event_type == p.event_type and overlap(t, p) > 0]
        pairs = [(i, j) for _, i, j in sorted(ranked)]
    else:
        raise ValueError(f"未知匹配方式：{mode}")
    used_t, used_p, matches = set(), set(), []
    for ti, pi in pairs:
        if ti not in used_t and pi not in used_p:
            used_t.add(ti)
            used_p.add(pi)
            matches.append((truths[ti], preds[pi]))
    missed = [t for i, t in enumerate(truths) if i not in used_t]
    false_alarms = []
    for i, p in enumerate(preds):
        if i in used_p:
            continue
        nm = next((n for n in near_miss if n.video == p.video and n.event_type == p.event_type
                   and overlap(n, p) > 0), None)
        false_alarms.append((p, nm))
    matches.sort(key=lambda m: (m[0].video, m[0].start))
    return matches, missed, false_alarms


def evaluate(truths: Sequence[Interval], preds: Sequence[Interval], durations: dict[str, float],
             near_miss: Sequence[Interval] = (), dwell_s: float = 8.0,
             *, mode: str = "strict") -> tuple[dict, list[VideoResult]]:
    """按视频分别配对，返回总体指标和每个视频的明细。

    Args:
        truths: 全部真实事件。
        preds: 全部预测事件。
        durations: 每个视频的时长（秒），用于算每小时误报。
        near_miss: 临界动作。
        dwell_s: 同一批规则的停留阈值（秒），用于估算视频时间轴上的触发偏移。

    Returns:
        ``(summary, per_video)``。
    """
    per_video = []
    offsets, alarms = [], []
    for video in sorted(durations):
        t = [x for x in truths if x.video == video]
        p = [x for x in preds if x.video == video]
        n = [x for x in near_miss if x.video == video]
        matches, missed, fas = match_events(t, p, n, mode=mode)
        per_video.append(VideoResult(
            video=video, duration_s=durations[video], truths=len(t), predictions=len(p),
            tp=len(matches), fn=len(missed), fp=len(fas),
            fp_near_miss=sum(1 for _, nm in fas if nm is not None),
            matches=[{"truth": asdict(a), "pred": asdict(b),
                      "temporal_iou": float(temporal_iou(a, b)),
                      "start_offset_s": round(b.start - a.start, 1),
                      "alarm_after_s": round(b.start + dwell_s - a.start, 1)}
                     for a, b in matches],
            missed=[asdict(x) for x in missed],
            false_alarms=[{"pred": asdict(a), "near_miss": asdict(b) if b else None} for a, b in fas],
        ))
        offsets += [abs(b.start - a.start) for a, b in matches]
        alarms += [b.start + dwell_s - a.start for a, b in matches]
    tp = sum(v.tp for v in per_video)
    n_truth = sum(v.truths for v in per_video)
    n_pred = sum(v.predictions for v in per_video)
    fp = sum(v.fp for v in per_video)
    hours = sum(durations.values()) / 3600
    recall = tp / n_truth if n_truth else 0.0
    precision = tp / n_pred if n_pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "matching": mode,
        "false_alarm_share": round(fp / n_pred, 4) if n_pred else None,
        "videos": len(per_video),
        "total_minutes": round(sum(durations.values()) / 60, 1),
        "truth_events": n_truth,
        "predicted_events": n_pred,
        "tp": tp,
        "fn": n_truth - tp,
        "fp": fp,
        "fp_near_miss": sum(v.fp_near_miss for v in per_video),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "false_alarms_per_hour": round(fp / hours, 2) if hours else None,
        "median_start_offset_s": round(median(offsets), 1) if offsets else None,
        "median_alarm_after_s": round(median(alarms), 1) if alarms else None,
    }
    return summary, per_video


# ---------------------------------------------------------------------- 读写
def read_intervals(path: Path) -> list[Interval]:
    """读取标注 CSV（字段 video,event_type,start_s,end_s,object…），文件不存在返回空列表。"""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [Interval(r["video"].strip(), r["event_type"].strip(), float(r["start_s"]),
                         float(r["end_s"]), (r.get("object") or "").strip())
                for r in csv.DictReader(fh) if r.get("video")]


def read_manifest(path: Path) -> list[dict]:
    """读取评测清单：每行一个视频及其规则文件（相对清单所在目录）。"""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r.get("video")]


def run_system(video: Path, rules_path: Path, workdir: Path) -> tuple[list[Interval], float, float]:
    """用与界面相同的参数跑一遍分析，返回预测事件、视频时长和耗时。

    与界面默认一致：自适应采样（config.json）、两阶段复核开启、首帧当空场比对、
    max_gap 2.5 秒、不切块扫描。
    """
    from .ai_core.detector import YoloV8Onnx
    from .ai_core.pipeline import VideoPipeline
    from .ai_core.recheck import RecheckParams, Rechecker
    from .ai_core.rule_engine import load_rules
    from .ai_core.sampler import SamplerParams
    from .config import load_config, model_path
    from .storage import Database

    cfg = load_config()
    m = cfg["model"]
    detector = YoloV8Onnx(model_path(cfg), input_size=int(m["input_size"]), conf_thr=float(m["conf_thr"]),
                          iou_thr=float(m["iou_thr"]), providers=m.get("providers"), threads=int(m["threads"]))
    rules = load_rules(rules_path)
    re_cfg = cfg.get("recheck", {})
    rechecker = Rechecker(detector, RecheckParams(
        conf_low=float(re_cfg.get("conf_low", 0.25)), conf_high=float(re_cfg.get("conf_high", 0.45)),
        expand=float(re_cfg.get("expand", 1.6)))) if re_cfg.get("enable", True) else None
    s = cfg["sampler"]
    db = Database(workdir / "eval.db")
    try:
        pipeline = VideoPipeline(
            db, detector, rules, data_dir=workdir, save_evidence=False, max_gap_s=2.5,
            sampler_params=SamplerParams(fps_min=float(s["fps_min"]), fps_max=float(s["fps_max"]),
                                         diff_thr=float(s["diff_thr"]), blur_thr=float(s["blur_thr"]),
                                         info_floor=float(s.get("info_floor", 0.10))),
            rechecker=rechecker)
        started = time.perf_counter()
        stats = pipeline.run(video, use_first_frame_reference=True)
        elapsed = time.perf_counter() - started
        rows = db.conn.execute(
            """SELECT r.event_type, e.start_ts, e.end_ts, e.object_name FROM events e
               LEFT JOIN rules r ON r.id = e.rule_id ORDER BY e.start_ts""").fetchall()
        preds = [Interval(video.name, r["event_type"], float(r["start_ts"]), float(r["end_ts"]),
                          r["object_name"] or "") for r in rows]
        return preds, float(stats.duration_s), elapsed
    finally:
        db.close()


def write_predictions(path: Path, preds: Sequence[Interval]) -> None:
    """把预测事件写成与标注同格式的 CSV，方便人工核对或下次用 --events-csv 复评。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "event_id", "event_type", "start_s", "end_s", "object"])
        counters: dict[str, int] = {}
        for p in preds:
            counters[p.video] = counters.get(p.video, 0) + 1
            w.writerow([p.video, counters[p.video], p.event_type, str(p.start), str(p.end), p.label])


def write_metrics(path: Path, results: Sequence[VideoResult]) -> None:
    """逐片和总体导出指标。比例用 0～1，小样本按总数合并，不平均百分比。

    触发偏移为视频时间轴估算，提前为负；复算模式没有实测推理时间，留空吞吐。
    """
    rows = list(results)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video", "tp", "fp", "fn", "precision", "recall", "f1",
                         "false_alarm_share", "mean_estimated_alarm_offset_s", "duration_s",
                         "inference_elapsed_s", "throughput_x"])
        for name, group in [(v.video, [v]) for v in rows] + [("TOTAL", rows)]:
            tp, fp, fn = (sum(getattr(v, key) for v in group) for key in ("tp", "fp", "fn"))
            offsets = [m["alarm_after_s"] for v in group for m in v.matches]
            duration = sum(v.duration_s for v in group)
            elapsed = sum(v.elapsed_s or 0 for v in group) if all(v.elapsed_s is not None for v in group) else 0
            writer.writerow([name, tp, fp, fn, round(tp / (tp + fp), 4) if tp + fp else 0,
                             round(tp / (tp + fn), 4) if tp + fn else 0,
                             round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else 0,
                             round(fp / (tp + fp), 4) if tp + fp else "",
                             round(sum(offsets) / len(offsets), 3) if offsets else "", round(duration, 3),
                             round(elapsed, 3) if elapsed else "", round(duration / elapsed, 3) if elapsed else ""])


def render_report(summary: dict, per_video: list[VideoResult]) -> str:
    """生成 Markdown 评测报告。"""
    pct = lambda x: f"{x * 100:.1f}%"  # noqa: E731
    method = ('主评测：时间交并比严格大于 50%，最大数量一对一匹配' if summary['matching'] == 'strict'
              else '宽松对照：正时间重叠，按重叠时长降序一对一匹配')
    share = summary['false_alarm_share']
    lines = [
        "# 帧巡 · 事件级评测结果", "", method, "",
        '- 同片同事件类型，本批每片一个通道区域；不以物体类别作为命中条件。',
        '- 误报占告警：' + (pct(share) if share is not None else '无告警，不适用'),
        f"- 视频 {summary['videos']} 段，共 {summary['total_minutes']} 分钟",
        f"- 真实事件 {summary['truth_events']} 个，系统告警 {summary['predicted_events']} 条", "",
        "| 指标 | 数值 |", "|---|---|",
        f"| 召回率（找到的真实事件比例） | **{pct(summary['recall'])}**（{summary['tp']}/{summary['truth_events']}） |",
        f"| 精确率（告警中正确的比例） | **{pct(summary['precision'])}**（{summary['tp']}/{summary['predicted_events']}） |",
        f"| F1 | {summary['f1']:.3f} |",
        f"| 误报 | {summary['fp']} 条（其中临界动作 {summary['fp_near_miss']} 条），"
        f"约 {summary['false_alarms_per_hour']} 条/小时 |",
        f"| 起点偏差中位数 | {summary['median_start_offset_s']} 秒（系统起点与参考标注起点的绝对差） |",
        f"| 估算触发偏移中位数 | {summary['median_alarm_after_s']} 秒（预测起点加停留阈值，再减标注起点；非界面耗时） |", "",
        "## 分视频", "",
        "| 视频 | 时长 | 真实 | 告警 | 命中 | 漏报 | 误报 | 处理耗时 |", "|---|---|---|---|---|---|---|---|",
    ]
    for v in per_video:
        el = f"{v.elapsed_s:.0f} 秒" if v.elapsed_s is not None else "-"
        lines.append(f"| {v.video} | {v.duration_s / 60:.1f} 分 | {v.truths} | {v.predictions} | "
                     f"{v.tp} | {v.fn} | {v.fp} | {el} |")
    for v in per_video:
        lines += ["", f"### {v.video}", "", "| 真实事件 | 系统告警 | 估算触发偏移 |", "|---|---|---|"]
        for m in v.matches:
            t, p = m["truth"], m["pred"]
            delta = m["alarm_after_s"]
            when = "提前" if delta < 0 else "滞后"
            lines.append(f"| {t['start']:g}–{t['end']:g}s {t['label']} | "
                         f"{p['start']:.1f}–{p['end']:.1f}s {p['label']} | {when} {abs(delta):.1f} 秒 |")
        for t in v.missed:
            lines.append(f"| {t['start']:g}–{t['end']:g}s {t['label']} | **漏报** | - |")
        for fa in v.false_alarms:
            p, nm = fa["pred"], fa["near_miss"]
            why = f"临界动作 {nm['start']:.1f}–{nm['end']:.1f}s" if nm else "未满足当前口径的一对一匹配条件"
            lines.append(f"| **误报**（{why}） | {p['start']:.1f}–{p['end']:.1f}s {p['label']} | - |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """命令行参数。"""
    p = argparse.ArgumentParser(prog="python -m zhunxun.evaluate", description="帧巡事件级评测")
    p.add_argument("--manifest", type=Path, default=EVAL_DIR / "manifest.csv", help="评测清单")
    p.add_argument("--labels", type=Path, default=EVAL_DIR / "labels.csv", help="真实事件标注")
    p.add_argument("--near-miss", type=Path, default=EVAL_DIR / "near_miss.csv", help="临界动作（可选）")
    p.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR, help="视频所在目录")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--events-csv", type=Path, help="指定已有预测，须与清单对应")
    source.add_argument("--infer", action="store_true", help="从原片重新推理；默认直接复算已保存预测")
    p.add_argument("--mode", choices=("strict", "overlap", "both"), default="both",
                   help="strict 为时间 IoU>0.5；overlap 为正重叠；默认分别复算两种")
    p.add_argument("--out-dir", type=Path, help="输出目录，默认为 eval/replay 或 eval/fresh")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：跑系统（或读已有预测）→ 匹配 → 打印并保存报告。"""
    args = build_parser().parse_args(argv)
    if not args.infer and args.events_csv is None:
        args.events_csv = DEFAULT_EVENTS
    if args.out_dir is None:
        folder = 'fresh' if args.infer else 'replay'
        args.out_dir = EVAL_DIR.parent / folder
        if args.mode == 'overlap':
            args.out_dir = args.out_dir / 'overlap'
    for path in (args.manifest, args.labels, args.events_csv):
        if path is not None and not path.is_file():
            print(f"找不到评测输入：{path}", file=sys.stderr)
            return 2
    manifest = read_manifest(args.manifest)
    if not manifest or len({row['video'] for row in manifest}) != len(manifest):
        print("评测清单为空或存在重复视频，请检查清单。", file=sys.stderr)
        return 2
    truths = read_intervals(args.labels)
    near_miss = read_intervals(args.near_miss)
    names = {row['video'] for row in manifest}
    if any(x.video not in names for x in (*truths, *near_miss)):
        print('标注包含清单外的视频，请一起指定清单、标注和短停文件。', file=sys.stderr)
        return 2
    preds: list[Interval] = []
    durations: dict[str, float] = {}
    elapsed: dict[str, float] = {}
    if args.events_csv:
        if args.events_csv.stat().st_size == 0:
            print("预测文件为空；若没有告警，请提供保留表头的 CSV。", file=sys.stderr)
            return 2
        preds = read_intervals(args.events_csv)
        # 交付版不带摄制原片。只从同目录历史摘要读取时长，命中与否完全重新计算。
        meta = args.events_csv.with_name("summary.json")
        recorded = {}
        if meta.is_file():
            try:
                videos = json.loads(meta.read_text(encoding="utf-8-sig"))["videos"]
                recorded = {v["video"]: float(v["duration_s"]) for v in videos}
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"无法使用历史时长，改读原片：{exc}", file=sys.stderr)
        if recorded and set(recorded) != names:
            print('预测所属视频与清单不符；请勿混用旧两段与标准 11 段输入。', file=sys.stderr)
            return 2
        if any(p.video not in names for p in preds):
            print("预测记录中存在清单以外的视频，请检查输入。", file=sys.stderr)
            return 2
        for name in sorted(names):
            duration = recorded.get(name, 0.0)
            if not math.isfinite(duration) or duration <= 0:
                video = args.videos_dir / name
                if not video.is_file():
                    print(f"缺少 {name} 的有效时长。请提供原片或预测文件同目录的 summary.json。", file=sys.stderr)
                    return 2
                import cv2

                cap = cv2.VideoCapture(str(video))
                try:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else 0.0
                finally:
                    cap.release()
                if not math.isfinite(duration) or duration <= 0:
                    print(f"无法读取视频时长：{video}", file=sys.stderr)
                    return 2
            durations[name] = duration
        if args.out_dir.resolve() == meta.parent.resolve():
            args.out_dir = args.out_dir / "replay"
    else:
        for row in manifest:
            video = args.videos_dir / row["video"]
            if not video.exists():
                print(f"找不到视频：{video}", file=sys.stderr)
                return 2
            print(f"分析 {row['video']} …", flush=True)
            with tempfile.TemporaryDirectory(prefix="fp_eval_") as tmp:
                p, dur, el = run_system(video, args.manifest.parent / row["rules"], Path(tmp))
            preds += p
            durations[row["video"]] = dur
            elapsed[row["video"]] = el
            print(f"  {len(p)} 条告警，视频 {dur:.0f} 秒，耗时 {el:.0f} 秒", flush=True)
    for x in (*truths, *near_miss, *preds):
        if not (math.isfinite(x.start) and math.isfinite(x.end)
                and 0 <= x.start < x.end <= durations[x.video] + .051):
            print(f'区间无效或超出片长：{x.video} {x.start}–{x.end}', file=sys.stderr)
            return 2
    if args.out_dir.resolve().is_relative_to((EVAL_DIR / 'inputs').resolve()):
        print('冻结输入目录不能用作输出位置。', file=sys.stderr)
        return 2
    modes = ('strict', 'overlap') if args.mode == 'both' else (args.mode,)
    for mode in modes:
        out = args.out_dir / 'overlap' if args.mode == 'both' and mode == 'overlap' else args.out_dir
        summary, per_video = evaluate(truths, preds, durations, near_miss, mode=mode)
        for v in per_video:
            v.elapsed_s = elapsed.get(v.video)
        out.mkdir(parents=True, exist_ok=True)
        if args.infer and out == args.out_dir:
            write_predictions(out / 'predictions.csv', preds)
        write_metrics(out / 'metrics.csv', per_video)
        data = {'summary': summary, 'videos': [asdict(v) for v in per_video]}
        (out / 'summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        report = render_report(summary, per_video)
        (out / '评测结果.md').write_text(report, encoding='utf-8')
        print(f"{mode}: 命中 {summary['tp']}，漏报 {summary['fn']}，误报 {summary['fp']}，"
              f"召回率 {summary['recall']:.1%}，精确率 {summary['precision']:.1%} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
