"""规则化事件判定：ROI + 类别 + 持续时长 + 冷却。

最小链路采用的判定方式
----------------------
对每条规则维护一个「在场片段」（run）：

* 命中条件：检测框**底边中点**落在归一化多边形内，类别在规则白名单，
  且置信度 >= ``conf_thr``；
* 片段内两次命中间隔超过 ``max_gap_s`` 视为离开，片段结束；
* 片段持续达到 ``dwell_s`` 时立即生成事件（入 events 表）；
* 片段结束时若已生成事件，回填真实 ``end_ts / duration / conf_avg``；
* 同一规则两次事件开始时间之间必须间隔 ``cooldown_s``，防止同一个人
  在门口来回走动刷屏。

这里不做多目标跟踪：首版按「规则区域是否持续有人/物」判定，后续可用
ByteTrack 或简单 IoU 跟踪替换，本模块接口不变。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .detector import Detection

SEVERITIES = {"low", "medium", "high"}


class RuleError(ValueError):
    """rules.json 字段非法。"""


@dataclass(frozen=True)
class Rule:
    id: int
    name: str
    event_type: str
    classes: frozenset[int]
    polygon: tuple[tuple[float, float], ...]
    dwell_s: float
    conf_thr: float
    cooldown_s: float
    severity: str
    enabled: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "event_type": self.event_type,
            "classes": sorted(self.classes),
            "polygon": [list(p) for p in self.polygon],
            "dwell_s": self.dwell_s,
            "conf_thr": self.conf_thr,
            "cooldown_s": self.cooldown_s,
            "severity": self.severity,
            "enabled": self.enabled,
        }


@dataclass(frozen=True)
class EventDraft:
    """达到 dwell 时生成的告警草稿，由流水线补证据并写库。"""

    token: str
    rule: Rule
    start_ts: float
    end_ts: float
    duration: float
    severity: str
    conf_avg: float
    peak_conf: float
    bbox: tuple[float, float, float, float]
    evidence_frame_no: int
    evidence_ts: float
    sample_count: int


@dataclass(frozen=True)
class EventUpdate:
    """片段结束后回填事件的真实结束时间。"""

    token: str
    end_ts: float
    duration: float
    conf_avg: float
    peak_conf: float
    sample_count: int


@dataclass
class EngineResult:
    drafts: list[EventDraft] = field(default_factory=list)
    updates: list[EventUpdate] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.drafts or self.updates)


@dataclass
class EngineStats:
    frames: int = 0
    detections: int = 0
    hits: int = 0
    events: int = 0
    cooldown_skips: int = 0
    closed_runs: int = 0


@dataclass
class _Run:
    start_ts: float
    last_ts: float
    start_frame: int
    last_frame: int
    count: int
    conf_sum: float
    best_conf: float
    best_box: tuple[float, float, float, float]
    best_frame: int
    best_ts: float
    emitted: bool = False

    @property
    def duration(self) -> float:
        return self.last_ts - self.start_ts

    @property
    def conf_avg(self) -> float:
        return self.conf_sum / self.count if self.count else 0.0

    def update(self, det: Detection, ts: float, frame_no: int) -> None:
        self.last_ts = ts
        self.last_frame = frame_no
        self.count += 1
        self.conf_sum += det.score
        if det.score > self.best_conf:
            self.best_conf = det.score
            self.best_box = det.box
            self.best_frame = frame_no
            self.best_ts = ts


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """射线法；polygon 为归一化坐标。"""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _validate_rule(raw: dict, index: int) -> Rule:
    try:
        name = str(raw["name"]).strip()
        event_type = str(raw["event_type"]).strip()
        classes = frozenset(int(c) for c in raw["classes"])
        polygon = tuple((float(p[0]), float(p[1])) for p in raw["polygon"])
        dwell_s = float(raw["dwell_s"])
        conf_thr = float(raw["conf_thr"])
        cooldown_s = float(raw["cooldown_s"])
        severity = str(raw["severity"]).lower()
        enabled = bool(raw.get("enabled", True))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise RuleError(f"第 {index} 条规则字段缺失或类型错误: {exc}") from exc

    if not name or not event_type:
        raise RuleError(f"第 {index} 条规则 name/event_type 不能为空")
    if not classes:
        raise RuleError(f"规则「{name}」classes 不能为空")
    if len(polygon) < 3:
        raise RuleError(f"规则「{name}」polygon 至少需要 3 个点")
    if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in polygon):
        raise RuleError(f"规则「{name}」polygon 坐标必须归一化到 0~1")
    if dwell_s < 0 or cooldown_s < 0:
        raise RuleError(f"规则「{name}」dwell_s/cooldown_s 不能为负")
    if not 0.0 < conf_thr < 1.0:
        raise RuleError(f"规则「{name}」conf_thr 必须在 (0,1) 内")
    if severity not in SEVERITIES:
        raise RuleError(f"规则「{name}」severity 必须是 {sorted(SEVERITIES)}")

    return Rule(
        id=index,
        name=name,
        event_type=event_type,
        classes=classes,
        polygon=polygon,
        dwell_s=dwell_s,
        conf_thr=conf_thr,
        cooldown_s=cooldown_s,
        severity=severity,
        enabled=enabled,
    )


def load_rules(path: str | Path) -> list[Rule]:
    rule_path = Path(path)
    try:
        raw = json.loads(rule_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuleError(f"规则文件无法读取: {rule_path}: {exc}") from exc
    return parse_rules(raw)


def parse_rules(raw: object) -> list[Rule]:
    """校验 rules.json 格式的列表（文件或数据库导出均可）。"""
    if not isinstance(raw, list):
        raise RuleError("rules.json 顶层必须是数组")
    rules = [_validate_rule(item, index + 1) for index, item in enumerate(raw)]
    if not rules:
        raise RuleError("rules.json 至少需要一条规则")
    names = [rule.name for rule in rules]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise RuleError(f"rules.json 规则名重复: {sorted(duplicates)}")
    if not any(rule.enabled for rule in rules):
        raise RuleError("rules.json 中没有启用的规则")
    return rules


class RuleEngine:
    def __init__(self, rules: Iterable[Rule], *, max_gap_s: float = 2.5) -> None:
        self.rules = list(rules)
        self.max_gap_s = float(max_gap_s)
        self._runs: dict[int, _Run] = {}
        self._last_event_end: dict[int, float] = {}
        self.stats = EngineStats()

    def reset(self) -> None:
        self._runs.clear()
        self._last_event_end.clear()
        self.stats = EngineStats()

    # ------------------------------------------------------------------ 主入口
    def update(
        self,
        ts: float,
        detections: Sequence[Detection],
        *,
        frame_no: int,
        frame_shape: tuple[int, int],
    ) -> EngineResult:
        """frame_shape = (height, width)，用于把像素框换算成归一化坐标。"""
        height, width = frame_shape
        result = EngineResult()
        self.stats.frames += 1
        self.stats.detections += len(detections)

        for rule in self.rules:
            if not rule.enabled:
                continue

            run = self._runs.get(rule.id)
            if run is not None and ts - run.last_ts > self.max_gap_s:
                self._close(rule, run, result)
                self._runs.pop(rule.id, None)
                run = None

            hit = self._best_hit(rule, detections, width, height)
            if hit is None:
                continue

            self.stats.hits += 1
            if run is None:
                last_end = self._last_event_end.get(rule.id, float("-inf"))
                if ts < last_end + rule.cooldown_s:
                    self.stats.cooldown_skips += 1
                    continue
                run = _Run(
                    start_ts=ts,
                    last_ts=ts,
                    start_frame=frame_no,
                    last_frame=frame_no,
                    count=0,
                    conf_sum=0.0,
                    best_conf=0.0,
                    best_box=hit.box,
                    best_frame=frame_no,
                    best_ts=ts,
                )
                self._runs[rule.id] = run
            run.update(hit, ts, frame_no)

            if not run.emitted and run.duration + 1e-9 >= rule.dwell_s:
                result.drafts.append(self._make_draft(rule, run))
                run.emitted = True
                self._last_event_end[rule.id] = run.last_ts
                self.stats.events += 1

        return result

    def flush(self) -> EngineResult:
        """视频结束时收尾所有片段。"""
        result = EngineResult()
        for rule in self.rules:
            run = self._runs.get(rule.id)
            if run is not None:
                self._close(rule, run, result)
        self._runs.clear()
        return result

    # ------------------------------------------------------------------ 内部
    def _best_hit(
        self,
        rule: Rule,
        detections: Sequence[Detection],
        width: int,
        height: int,
    ) -> Detection | None:
        best: Detection | None = None
        for det in detections:
            if det.class_id not in rule.classes or det.score < rule.conf_thr:
                continue
            nx, ny = det.bottom_center
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if point_in_polygon(nx / width, ny / height, rule.polygon) and (
                best is None or det.score > best.score
            ):
                best = det
        return best

    def _make_draft(self, rule: Rule, run: _Run) -> EventDraft:
        return EventDraft(
            token=f"r{rule.id}@{run.start_frame}",
            rule=rule,
            start_ts=run.start_ts,
            end_ts=run.last_ts,
            duration=run.duration,
            severity=rule.severity,
            conf_avg=run.conf_avg,
            peak_conf=run.best_conf,
            bbox=run.best_box,
            evidence_frame_no=run.best_frame,
            evidence_ts=run.best_ts,
            sample_count=run.count,
        )

    def _close(self, rule: Rule, run: _Run, result: EngineResult) -> None:
        self.stats.closed_runs += 1
        if run.emitted:
            result.updates.append(
                EventUpdate(
                    token=f"r{rule.id}@{run.start_frame}",
                    end_ts=run.last_ts,
                    duration=run.duration,
                    conf_avg=run.conf_avg,
                    peak_conf=run.best_conf,
                    sample_count=run.count,
                )
            )
        elif run.duration + 1e-9 >= rule.dwell_s:
            # 正常不会走到这里（每个命中帧都会检查 dwell），保留兜底。
            result.drafts.append(self._make_draft(rule, run))
            run.emitted = True
            self._last_event_end[rule.id] = run.last_ts
            self.stats.events += 1
