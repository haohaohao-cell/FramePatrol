"""最小可运行流水线：解码 → 自适应采样 → 单帧推理 → ROI 判定 → 事件/证据入库。

这一版是**顺序单线程**（正确性优先），接口按交接文档 §6 的并发模型预留：

    decode loop ──frame──> sampler ──sampled──> detector ──detections──> RuleEngine
                                                  │                         │
                                                  └──── evidence frame ─────┴──> SQLite

后续把 detector 换成推理线程池、解码放独立线程时，本模块的
``run()`` 统计字段和回调签名保持不变。
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..logger import get_logger
from ..storage import Database
from .detector import SUITCASE_CLASS_ID, Detection, YoloV8Onnx
from .occupancy import OBJECT_CLASSES, OccupancyDetector
from .recheck import Rechecker, iou
from .rule_engine import EngineResult, EventDraft, Rule, RuleEngine, point_in_polygon
from .sampler import AdaptiveSampler, SamplerParams

logger = get_logger("ai_core.pipeline")

ProgressCallback = Callable[[float, float], None]
Polygon = tuple[tuple[float, float], ...]


class PipelineError(RuntimeError):
    """视频打不开或流水线无法继续。"""


class PipelineCancelled(PipelineError):
    """调用方通过 should_stop 请求中止。"""


@dataclass
class RunStats:
    """一次视频处理的统计结果，命令行打印、界面显示和 run.json 都用它。

    包含视频基本信息（分辨率、帧率、时长）、帧数（总帧数 / 实际推理帧数）、
    检测与事件数量，以及解码、采样、推理、判定、写库各阶段耗时（秒）。
    """
    video_id: int = 0
    video_path: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_s: float = 0.0
    processed_s: float = 0.0
    frames_total: int = 0
    frames_sampled: int = 0
    detections_total: int = 0
    events_total: int = 0
    evidence_total: int = 0
    decode_s: float = 0.0
    sample_s: float = 0.0
    infer_s: float = 0.0
    rule_s: float = 0.0
    evidence_s: float = 0.0
    db_s: float = 0.0
    total_s: float = 0.0
    infer_ms_avg: float = 0.0
    sampled_fps: float = 0.0
    baseline_5fps: int = 0
    sampling_reduction: float = 0.0
    throughput_x: float = 0.0
    model: str = ""
    providers: list[str] = field(default_factory=list)
    sampler: dict[str, float] = field(default_factory=dict)
    recheck_total: int = 0
    recheck_improved: int = 0
    recheck_raised: int = 0
    recheck_s: float = 0.0

    def as_dict(self) -> dict[str, object]:
        """转成普通字典，方便写 JSON 或通过 Qt 信号传给界面。"""
        return asdict(self)


@dataclass
class _FrameRecord:
    frame_no: int
    ts: float
    frame: np.ndarray
    detections: list[Detection]


def _crop_offsets(start: int, end: int, size: int) -> list[int]:
    last = max(start, end - size)
    step = max(1, size * 2 // 3)
    return [*range(start, last, step), last]


class VideoPipeline:
    """视频分析主流程：解码 → 自适应采样 → 检测 → 复核 → 空场比对 → 规则判定 → 入库。

    ``ai_core`` 下其他模块各管一步，这个类把它们串起来，并负责证据图落盘、进度回报
    和取消。它不依赖任何界面代码，命令行（run_minimal.py）和界面后台线程（ui/worker.py）
    都直接调用 :meth:`run`。
    """
    def __init__(
        self,
        db: Database,
        detector: YoloV8Onnx,
        rules: Sequence[Rule],
        *,
        data_dir: str | Path,
        evidence_dir: str | Path | None = None,
        sampler_params: SamplerParams | None = None,
        save_evidence: bool = True,
        max_gap_s: float = 2.5,
        ring_size: int = 24,
        progress_cb: ProgressCallback | None = None,
        rechecker: Rechecker | None = None,
        tile_scan: bool = False,
    ) -> None:
        """创建处理流水线。

        Args:
            db: 已打开的数据库，事件与证据写入这里。
            detector: ONNX 检测器。
            rules: 本次启用的规则。
            data_dir: 运行期数据目录，证据图默认放在其下 ``evidence/``。
            evidence_dir: 证据图目录，覆盖默认位置。
            sampler_params: 自适应采样参数。
            save_evidence: 是否保存证据图。
            max_gap_s: 两次命中间隔超过该秒数视为目标离开。
            ring_size: 缓存最近多少个采样帧，用于事件前后关键帧。
            progress_cb: 进度回调 ``(进度 0~1, 当前秒数)``。
            rechecker: 低置信目标的二次复核器，None 表示关闭。
            tile_scan: 不比对空场时，是否把含“行李箱”的规则区域切块后再检测一遍，
                用来找画面里很小的箱子。每个采样帧要多跑 4~12 次推理，处理速度约降为
                三分之一，所以默认关闭；比对空场时本来就能发现静置物品，不需要它。
        """
        self.db = db
        self.detector = detector
        self.rechecker = rechecker
        self.rules = list(rules)
        self.tile_scan = bool(tile_scan)
        self._suitcase_regions = tuple(dict.fromkeys(
            rule.polygon for rule in self.rules
            if rule.enabled and SUITCASE_CLASS_ID in rule.classes
        )) if self.tile_scan else ()
        self.data_dir = Path(data_dir)
        self.evidence_dir = Path(evidence_dir) if evidence_dir else self.data_dir / "evidence"
        self.sampler_params = sampler_params or SamplerParams()
        self.save_evidence = save_evidence
        self.progress_cb = progress_cb
        self.ring: deque[_FrameRecord] = deque(maxlen=max(4, int(ring_size)))
        self.engine = RuleEngine(self.rules, max_gap_s=max_gap_s)
        self._open_events: dict[str, int] = {}
        self._last_progress_call = 0.0
        self._last_db_progress = 0.0

    def _suitcase_crops(self, width: int, height: int) -> dict[tuple[int, int, int, int], list[Polygon]]:
        """将监测区域分成重叠的小块，给靠近裁剪边缘的目标保留上下文。"""
        tile_size = max(2, round(0.24 * max(width, height)))
        margin = tile_size // 3
        crops: dict[tuple[int, int, int, int], list[Polygon]] = {}
        for polygon in self._suitcase_regions:
            xs, ys = zip(*polygon)
            left = max(0, int(min(xs) * width) - margin)
            right = min(width, int(max(xs) * width + 1) + margin)
            top = max(0, int(min(ys) * height) - margin)
            bottom = min(height, int(max(ys) * height + 1) + margin)
            for x in _crop_offsets(left, right, tile_size):
                for y in _crop_offsets(top, bottom, tile_size):
                    crop = (x, y, min(x + tile_size, right), min(y + tile_size, bottom))
                    crops.setdefault(crop, []).append(polygon)
        return crops

    def _detect_suitcases(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        crops: dict[tuple[int, int, int, int], list[Polygon]],
    ) -> None:
        height, width = frame.shape[:2]
        candidates = []
        for (left, top, right, bottom), polygons in crops.items():
            for det in self.detector.detect(frame[top:bottom, left:right],
                                            classes=[SUITCASE_CLASS_ID]):
                x, y = det.bottom_center
                if not any(point_in_polygon((left + x) / width, (top + y) / height, polygon)
                           for polygon in polygons):
                    continue
                x1, y1, x2, y2 = det.box
                candidates.append(Detection(det.class_id, det.class_name, det.score,
                                            (x1 + left, y1 + top, x2 + left, y2 + top)))
        if candidates:
            candidates.extend(hit for hit in detections if hit.class_id == SUITCASE_CLASS_ID)
            detections[:] = [hit for hit in detections if hit.class_id != SUITCASE_CLASS_ID]
            accepted = []
            for hit in sorted(candidates, key=lambda item: item.score, reverse=True):
                if all(iou(hit.box, previous.box) < 0.45 for previous in accepted):
                    accepted.append(hit)
            detections.extend(accepted)

    # ------------------------------------------------------------------ 主流程
    def run(
        self,
        video_path: str | Path,
        *,
        max_seconds: float | None = None,
        video_id: int | None = None,
        should_stop: Callable[[], bool] | None = None,
        saved_rule_ids: dict[str, int] | None = None,
        empty_reference: np.ndarray | None = None,
        use_first_frame_reference: bool = False,
    ) -> RunStats:
        """处理一段视频。

        video_id: 界面导入时已建好的 videos 记录；为空则新建。
        should_stop: 每帧检查一次，返回 True 时抛 :class:`PipelineCancelled`。
        saved_rule_ids: 已保存的规则名称到数据库 ID 的映射；提供时直接使用。
        empty_reference: 同一机位区域空着时的参考画面，OpenCV BGR 格式。
        use_first_frame_reference: 未指定参考画面时，用视频首帧检测后续新增物品。
        """
        path = Path(video_path)
        if not path.is_file():
            raise PipelineError(f"视频不存在: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise PipelineError(f"无法打开视频（编码器不支持或文件损坏）: {path}")

        stats = RunStats(video_path=str(path), model=self.detector.model_path.name)
        stats.providers = list(self.detector.providers)
        stats.sampler = {
            "fps_min": self.sampler_params.fps_min,
            "fps_max": self.sampler_params.fps_max,
            "diff_thr": self.sampler_params.diff_thr,
            "blur_thr": self.sampler_params.blur_thr,
        }

        try:
            stats.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            stats.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            stats.fps = raw_fps if 0.0 < raw_fps <= 240.0 else 25.0
            declared = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            frame_count = int(declared) if np.isfinite(declared) and declared > 0 else 0
            stats.duration_s = frame_count / stats.fps
            if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
                raise PipelineError("限时分析的时长必须为正数。")
            # 时间上限由调用方主动设置，不能将主动停止误判为解码中断。
            limit_reached = False

            if video_id is None:
                stats.video_id = self.db.insert_video(
                    str(path.resolve()),
                    fps=stats.fps,
                    width=stats.width,
                    height=stats.height,
                    duration=stats.duration_s,
                    status="processing",
                )
            else:
                stats.video_id = int(video_id)
                self.db.update_video(
                    stats.video_id,
                    fps=stats.fps,
                    width=stats.width,
                    height=stats.height,
                    duration=stats.duration_s,
                    status="processing",
                    progress=0.0,
                )
            rule_ids = saved_rule_ids
            if rule_ids is None:
                rule_ids = self.db.sync_rules([rule.as_dict() for rule in self.rules])
            rule_db_ids = {rule.id: rule_ids.get(rule.name) for rule in self.rules}

            sampler = AdaptiveSampler(self.sampler_params)
            occupancy_rules = [r for r in self.rules if r.enabled and r.event_type == "passage_blocked"
                               and r.classes & OBJECT_CLASSES]
            background = None
            suitcase_crops = self._suitcase_crops(stats.width, stats.height)
            self.engine.reset()
            if self.rechecker is not None:
                self.rechecker.reset()
            self._open_events.clear()
            self.ring.clear()

            started = time.perf_counter()
            frame_no = 0
            last_frame_ts = 0.0
            while True:
                if should_stop is not None and should_stop():
                    raise PipelineCancelled("用户取消处理")
                # 按帧序号计时，在解码前判断主动限时，避免多读下一帧。
                ts = frame_no / stats.fps
                if max_seconds is not None and ts + 1e-9 >= max_seconds:
                    limit_reached = True
                    break
                tick = time.perf_counter()
                ok, frame = cap.read()
                stats.decode_s += time.perf_counter() - tick
                if not ok or frame is None:
                    break
                last_frame_ts = ts

                stats.frames_total += 1
                if frame_no == 0 and occupancy_rules:
                    reference = empty_reference
                    if reference is None and use_first_frame_reference:
                        reference = frame
                    if reference is not None:
                        original_ratio = frame.shape[1] / frame.shape[0]
                        reference_ratio = reference.shape[1] / reference.shape[0]
                        if abs(reference_ratio / original_ratio - 1.0) > 0.05:
                            raise PipelineError("空场图片与视频的画面比例不同，请使用同一机位的完整截图。")
                        background = OccupancyDetector(reference, occupancy_rules, frame.shape[:2])

                tick = time.perf_counter()
                decision = sampler.update(ts, frame, frame_no=frame_no)
                stats.sample_s += time.perf_counter() - tick

                if not decision.should_sample:
                    self._maybe_progress(stats, ts)
                    frame_no += 1
                    continue

                stats.frames_sampled += 1
                tick = time.perf_counter()
                detections = self.detector.detect(frame)
                if suitcase_crops and background is None:
                    self._detect_suitcases(frame, detections, suitcase_crops)
                stats.infer_s += time.perf_counter() - tick
                if self.rechecker is not None:
                    detections = self.rechecker.refine(frame, detections)
                occupancy = None
                if background is not None:
                    occupancy = {rule.id: [] for rule in occupancy_rules}
                    occupancy.update(background.detect(frame, detections, self.detector))
                stats.detections_total += len(detections)

                record = _FrameRecord(frame_no, ts, frame, detections + [
                    hit for hits in (occupancy or {}).values() for hit in hits if hit.class_id < 0
                ])
                self.ring.append(record)

                tick = time.perf_counter()
                result = self.engine.update(
                    ts, detections, frame_no=frame_no, frame_shape=frame.shape[:2], occupancy=occupancy,
                )
                stats.rule_s += time.perf_counter() - tick

                if result:
                    tick = time.perf_counter()
                    self._persist(result, stats, rule_db_ids, current=record)
                    stats.db_s += time.perf_counter() - tick

                self._maybe_progress(stats, ts)
                frame_no += 1

            # OpenCV 对正常 EOF 和解码中断都可能返回 False。已知帧数时核对实际读取量；
            # 容器索引容忍 1～2 帧误差，未知总帧数时不虚构完整时长。
            decoded_s = stats.frames_total / stats.fps
            stats.processed_s = min(decoded_s, max_seconds) if max_seconds is not None else decoded_s
            expected_s = stats.duration_s
            if max_seconds is not None:
                expected_s = min(expected_s, max_seconds)
            if not stats.frames_total or (not limit_reached and
                                          expected_s - decoded_s > 2 / stats.fps + 1e-9):
                progress = min(0.99, decoded_s / stats.duration_s) if stats.duration_s else 0.0
                self.db.update_video(stats.video_id, status='failed', progress=progress)
                self._emit_progress(progress, decoded_s)
                raise PipelineError(
                    f'视频解码提前中断：已读取 {stats.frames_total} 帧（{decoded_s:.2f} 秒），'
                    f'预计处理 {expected_s:.2f} 秒。请核对原片是否完整或尝试转码；已保存事件仅为部分结果。')
            if not limit_reached:
                stats.duration_s = decoded_s
                self.db.update_video(stats.video_id, duration=decoded_s)
            tick = time.perf_counter()
            result = self.engine.flush()
            stats.rule_s += time.perf_counter() - tick
            if result:
                tick = time.perf_counter()
                fallback = self.ring[-1] if self.ring else None
                self._persist(result, stats, rule_db_ids, current=fallback)
                stats.db_s += time.perf_counter() - tick

            stats.total_s = time.perf_counter() - started
            if self.rechecker is not None:
                rs = self.rechecker.stats
                stats.recheck_total, stats.recheck_improved = rs.total, rs.improved
                stats.recheck_raised, stats.recheck_s = rs.raised, rs.seconds
            stats.events_total = len(self.db.list_events(stats.video_id))
            stats.evidence_total = sum(
                len(self.db.list_evidence(int(event["id"])))
                for event in self.db.list_events(stats.video_id)
            )
            stats.infer_ms_avg = (
                stats.infer_s * 1000.0 / stats.frames_sampled if stats.frames_sampled else 0.0
            )
            stats.sampled_fps = (
                stats.frames_sampled / stats.processed_s if stats.processed_s > 0 else 0.0
            )
            stats.baseline_5fps = int(stats.processed_s * 5) + 1
            stats.sampling_reduction = (
                1.0 - stats.frames_sampled / stats.baseline_5fps
                if stats.baseline_5fps
                else 0.0
            )
            stats.throughput_x = (
                stats.processed_s / stats.total_s if stats.total_s > 0 else 0.0
            )

            self.db.update_video(stats.video_id, status="done", progress=1.0)
            self._emit_progress(1.0, last_frame_ts)
            logger.info(
                "处理完成 video_id=%d 帧 %d/%d（采样 %.1f%%）检测 %d 个目标 事件 %d 条 "
                "耗时 %.2fs（%.2fx 实时，单帧推理 %.1f ms）",
                stats.video_id,
                stats.frames_sampled,
                stats.frames_total,
                stats.frames_sampled / stats.frames_total * 100
                if stats.frames_total
                else 0.0,
                stats.detections_total,
                stats.events_total,
                stats.total_s,
                stats.throughput_x,
                stats.infer_ms_avg,
            )
            return stats
        except PipelineCancelled:
            if stats.video_id:
                self.db.update_video(stats.video_id, status="cancelled")
            logger.info("处理已取消: %s", path)
            raise
        except Exception:
            if stats.video_id:
                try:
                    self.db.update_video(stats.video_id, status="failed")
                except Exception:  # pragma: no cover - 保留原始异常
                    logger.exception("标记视频失败状态时出错")
            logger.exception("视频处理失败: %s", path)
            raise
        finally:
            cap.release()

    # ------------------------------------------------------------------ 入库
    def _persist(
        self,
        result: EngineResult,
        stats: RunStats,
        rule_db_ids: dict[int, int | None],
        *,
        current: _FrameRecord | None,
    ) -> None:
        for draft in result.drafts:
            record = self._find_record(draft.evidence_frame_no) or current
            if record is None:
                logger.warning("事件 %s 找不到证据帧，跳过入库", draft.token)
                continue
            tick = time.perf_counter()
            thumb_path, evidence_written = self._write_evidence(
                stats.video_id, draft, record
            )
            stats.evidence_s += time.perf_counter() - tick

            tick = time.perf_counter()
            try:
                if evidence_written and thumb_path:
                    event_id, _ = self.db.add_event_with_evidence(
                        video_id=stats.video_id,
                        rule_id=rule_db_ids.get(draft.rule.id),
                        start_ts=draft.start_ts,
                        end_ts=draft.end_ts,
                        duration=draft.duration,
                        severity=draft.severity,
                        conf_avg=draft.conf_avg,
                        frame_no=record.frame_no,
                        ts=record.ts,
                        thumb_path=thumb_path,
                        bbox=draft.bbox,
                        conf=draft.peak_conf,
                        stage="first",
                        object_name=draft.object_name,
                    )
                else:
                    with self.db.transaction():
                        event_id = self.db.insert_event(
                            stats.video_id,
                            rule_db_ids.get(draft.rule.id),
                            draft.start_ts,
                            draft.end_ts,
                            draft.duration,
                            draft.severity,
                            draft.conf_avg,
                            object_name=draft.object_name,
                        )
                self._open_events[draft.token] = event_id
            finally:
                stats.db_s += time.perf_counter() - tick
            logger.info(
                "事件 #%s [%s] %.1fs-%.1fs（%.1fs，conf=%.2f）frame=%d",
                event_id,
                draft.rule.name,
                draft.start_ts,
                draft.end_ts,
                draft.duration,
                draft.conf_avg,
                record.frame_no,
            )

        for update in result.updates:
            event_id = self._open_events.pop(update.token, None)
            if event_id is None:
                logger.debug("收到未登记事件的更新: %s", update.token)
                continue
            tick = time.perf_counter()
            try:
                self.db.update_event(
                    event_id,
                    end_ts=update.end_ts,
                    duration=update.duration,
                    conf_avg=update.conf_avg,
                    object_name=update.object_name,
                )
            finally:
                stats.db_s += time.perf_counter() - tick

    def _find_record(self, frame_no: int) -> _FrameRecord | None:
        for record in reversed(self.ring):
            if record.frame_no == frame_no:
                return record
        return None

    def _write_evidence(
        self, video_id: int, draft: EventDraft, record: _FrameRecord
    ) -> tuple[str, bool]:
        """返回 (数据库中的相对路径, 是否真的写了文件)。"""
        if not self.save_evidence:
            return "", False
        event_dir = self.evidence_dir / f"video_{video_id:04d}"
        event_dir.mkdir(parents=True, exist_ok=True)
        token = draft.token.replace("@", "_").replace(":", "_")
        filename = f"evt_{token}_{record.frame_no:06d}.jpg"
        path = event_dir / filename
        annotated = self._annotate(record, draft)
        ok, buffer = cv2.imencode(
            ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        )
        if not ok:
            logger.warning("证据帧编码失败: %s", path)
            return "", False
        # 不用 cv2.imwrite：Windows 下 OpenCV 对非 ASCII 路径会静默失败，
        # 而本项目的目录名可能是中文（如 D:\python课作业）。
        path.write_bytes(buffer.tobytes())
        try:
            rel = path.relative_to(self.data_dir).as_posix()
        except ValueError:
            rel = str(path.resolve())
        return rel, True

    def _annotate(self, record: _FrameRecord, draft: EventDraft) -> np.ndarray:
        frame = record.frame.copy()
        height, width = frame.shape[:2]
        color = (32, 32, 220) if draft.severity == "high" else (0, 165, 255)

        polygon = np.array(
            [[int(x * width), int(y * height)] for x, y in draft.rule.polygon],
            dtype=np.int32,
        )
        cv2.polylines(frame, [polygon], True, (0, 220, 0), 2)

        for det in record.detections:
            x1, y1, x2, y2 = (int(v) for v in det.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
            cv2.putText(
                frame,
                f"{det.class_name} {det.score:.2f}",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (160, 160, 160),
                1,
                cv2.LINE_AA,
            )

        x1, y1, x2, y2 = (int(v) for v in draft.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

        label = (
            f"{draft.rule.event_type.upper()} #{draft.rule.id}  conf {draft.peak_conf:.2f}  "
            f"t={draft.start_ts:.1f}s  dwell={draft.duration:.1f}s"
        )
        cv2.rectangle(frame, (0, 0), (width, 30), (20, 20, 20), -1)
        cv2.putText(
            frame,
            label,
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"FRAME {record.frame_no}  T={record.ts:.2f}s  {width}x{height}",
            (8, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------------------ 进度
    def _maybe_progress(self, stats: RunStats, ts: float) -> None:
        now = time.perf_counter()
        # 帧数未知时不展示虚假的 99.9%；完成校验后再发出 100%。
        progress = max(0.0, min(ts / stats.duration_s, 0.99)) if stats.duration_s else 0.0
        if now - self._last_progress_call >= 0.2:
            self._last_progress_call = now
            self._emit_progress(progress, ts)
        if stats.video_id and now - self._last_db_progress >= 1.0:
            self._last_db_progress = now
            try:
                self.db.update_video(stats.video_id, progress=progress)
            except Exception:  # pragma: no cover - 进度失败不应中断处理
                logger.exception("更新进度失败")

    def _emit_progress(self, progress: float, ts: float) -> None:
        if self.progress_cb is None:
            return
        try:
            self.progress_cb(progress, ts)
        except Exception:  # pragma: no cover - UI 回调异常不拖垮流水线
            logger.exception("进度回调异常")
