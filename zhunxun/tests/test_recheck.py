"""两阶段复核：灰区筛选、裁剪外扩、坐标回映与分数融合。"""

from __future__ import annotations

import numpy as np
import pytest

from zhunxun.ai_core.detector import Detection
from zhunxun.ai_core.recheck import RecheckParams, Rechecker, expand_box, iou


class CropDetector:
    """假检测器：在裁剪块中心返回一个高分同类框，并记录调用。"""

    def __init__(self, score: float = 0.8) -> None:
        self.score = score
        self.calls: list[tuple[int, int]] = []

    def detect(self, frame, *, conf_thr=None, classes=None):
        h, w = frame.shape[:2]
        self.calls.append((w, h))
        cls = list(classes)[0]
        # 与外扩前的原框重合：原框占裁剪块中间 1/1.6
        mw, mh = w / 1.6, h / 1.6
        box = ((w - mw) / 2, (h - mh) / 2, (w + mw) / 2, (h + mh) / 2)
        return [Detection(cls, "person", self.score, box)]


def _frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_expand_box_clamps_to_image():
    assert expand_box((0, 0, 10, 10), 1.6, 96, 640, 480) == (0, 0, 53, 53)
    x1, y1, x2, y2 = expand_box((300, 200, 340, 280), 1.6, 16, 640, 480)
    assert x2 - x1 == 64 and y2 - y1 == 128


def test_only_gray_zone_is_rechecked():
    det = CropDetector()
    r = Rechecker(det, RecheckParams(min_crop=16))
    dets = [
        Detection(0, "person", 0.9, (10, 10, 60, 120)),   # 已可信，不复核
        Detection(0, "person", 0.1, (100, 10, 150, 120)),  # 太低，不复核
        Detection(0, "person", 0.3, (300, 200, 340, 280)),  # 灰区
    ]
    out = r.refine(_frame(), dets)
    assert len(det.calls) == 1
    assert out[0].score == 0.9 and out[1].score == 0.1
    assert out[2].score == pytest.approx(0.8)
    assert out[2].box == dets[2].box  # 框位置保持首轮
    assert r.stats.total == 1 and r.stats.improved == 1 and r.stats.raised == 1


def test_lower_recheck_score_never_reduces():
    r = Rechecker(CropDetector(score=0.2), RecheckParams(min_crop=16))
    out = r.refine(_frame(), [Detection(0, "person", 0.35, (300, 200, 340, 280))])
    assert out[0].score == pytest.approx(0.35)
    assert r.stats.total == 1 and r.stats.improved == 0 and r.stats.raised == 0


def test_max_per_frame_limit():
    det = CropDetector()
    r = Rechecker(det, RecheckParams(max_per_frame=2, min_crop=16))
    dets = [Detection(0, "person", 0.3 + i * 0.01, (50 * i, 10, 50 * i + 40, 90)) for i in range(5)]
    r.refine(_frame(), dets)
    assert len(det.calls) == 2


def test_iou_and_param_validation():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    with pytest.raises(ValueError):
        RecheckParams(conf_low=0.5, conf_high=0.4)
