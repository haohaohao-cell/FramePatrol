"""两阶段复核：对首轮低置信目标裁剪放大后二次推理，取较高分。

动机
----
固定机位下，远处或夜间的目标在 640 输入里只有几十个像素，首轮分数常落在
0.25~0.45 的"灰区"：直接丢弃会漏报，直接采用又会误报。复核只对灰区目标
做一次局部放大推理，代价远小于整帧提高分辨率。

流程
----
1. 首轮 ``conf ∈ [conf_low, conf_high)`` 的目标按分数从高到低，每帧至多 ``max_per_frame`` 个；
2. 以目标框中心外扩 ``expand`` 倍裁剪（不小于 ``min_crop`` 像素），送入同一检测器，
   letterbox 会把小裁剪块放大到 640；
3. 在裁剪结果里找同类、与原框 IoU ≥ ``iou_match`` 的框，分数取 ``max(首轮, 复核)``；
4. 统计复核次数与"改判"次数（复核后分数 ≥ conf_high，即从灰区升为可信）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .detector import Detection


@dataclass(frozen=True)
class RecheckParams:
    """两阶段复核参数。

    Attributes:
        conf_low: 灰区下限，低于它的目标直接丢弃，不复核。
        conf_high: 灰区上限（也是“可信”线），高于它的目标不需要复核。
        expand: 裁剪时把检测框向外扩大的倍数，保留一些上下文。
        min_crop: 裁剪区域的最小边长（像素），太小的框放大后会糊。
        max_per_frame: 每帧最多复核几个目标，控制额外耗时。
        iou_match: 复核结果与原框的 IoU 至少这么大才算同一个目标。
    """
    conf_low: float = 0.25
    conf_high: float = 0.45
    expand: float = 1.6
    min_crop: int = 96
    max_per_frame: int = 4
    iou_match: float = 0.3

    def __post_init__(self) -> None:
        if not 0.0 < self.conf_low < self.conf_high < 1.0:
            raise ValueError("需要 0 < conf_low < conf_high < 1")
        if self.expand < 1.0:
            raise ValueError("expand 必须 ≥ 1")


@dataclass
class RecheckStats:
    """复核统计：复核次数、分数提高次数、升为可信（≥ conf_high）次数和累计耗时。"""
    total: int = 0       # 复核次数
    improved: int = 0    # 复核后升到 conf_high 以上
    raised: int = 0      # 分数有提高（含未过线）
    seconds: float = 0.0

    @property
    def improve_rate(self) -> float:
        """改判率：复核后升为可信的比例，没复核过时为 0。"""
        return self.improved / self.total if self.total else 0.0


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """计算两个框的交并比（IoU），框格式为 (x1, y1, x2, y2)。

    Returns:
        0~1 之间的数，越大重合越多；两个框都没有面积时返回 0。
    """
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def expand_box(box: tuple[float, float, float, float], factor: float, min_size: int,
               width: int, height: int) -> tuple[int, int, int, int]:
    """以框中心外扩，裁剪到图像范围内，返回整数 xyxy。"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w = max((box[2] - box[0]) * factor, min_size)
    h = max((box[3] - box[1]) * factor, min_size)
    x1 = int(max(0, round(cx - w / 2)))
    y1 = int(max(0, round(cy - h / 2)))
    x2 = int(min(width, round(cx + w / 2)))
    y2 = int(min(height, round(cy + h / 2)))
    return x1, y1, x2, y2


class Rechecker:
    """包装一个检测器（需提供 ``detect(frame, conf_thr=, classes=)``）。"""

    def __init__(self, detector, params: RecheckParams | None = None) -> None:
        self.detector = detector
        self.params = params or RecheckParams()
        self.stats = RecheckStats()

    def reset(self) -> None:
        """清零统计，处理新视频前调用。"""
        self.stats = RecheckStats()

    def refine(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        """对“灰区”目标做第二次识别，分数只升不降。

        首轮置信度落在 [conf_low, conf_high) 的目标往往是远处的小人或被遮挡的物体。
        把它所在区域外扩 ``expand`` 倍裁出来，放大到模型输入尺寸再推理一次：
        目标在裁剪图里变大了，模型更容易认准。取两次中较高的分数。

        Args:
            frame: 当前 BGR 帧。
            detections: 首轮检测结果。

        Returns:
            新的检测列表（原列表不修改）；只有灰区目标的分数可能被提高。
        """
        p = self.params
        gray = [i for i, d in enumerate(detections) if p.conf_low <= d.score < p.conf_high]
        if not gray:
            return detections
        gray.sort(key=lambda i: detections[i].score, reverse=True)
        height, width = frame.shape[:2]
        out = list(detections)
        started = time.perf_counter()
        for i in gray[: p.max_per_frame]:
            det = detections[i]
            x1, y1, x2, y2 = expand_box(det.box, p.expand, p.min_crop, width, height)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = frame[y1:y2, x1:x2]
            candidates = self.detector.detect(crop, conf_thr=p.conf_low * 0.5,
                                              classes=[det.class_id])
            best = det.score
            for cand in candidates:
                mapped = (cand.box[0] + x1, cand.box[1] + y1, cand.box[2] + x1, cand.box[3] + y1)
                if cand.class_id == det.class_id and iou(mapped, det.box) >= p.iou_match:
                    best = max(best, float(cand.score))
            self.stats.total += 1
            if best > det.score:
                self.stats.raised += 1
                out[i] = Detection(det.class_id, det.class_name, best, det.box)
            if best >= p.conf_high:
                self.stats.improved += 1
        self.stats.seconds += time.perf_counter() - started
        return out
