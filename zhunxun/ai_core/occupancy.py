"""Detect objects that remain in a region relative to an empty reference frame."""

from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection, YoloV8Onnx
from .recheck import iou
from .rule_engine import Rule, point_in_polygon

UNKNOWN_OBJECT = "unknown_object"
OBJECT_CLASSES = frozenset({24, 26, 28, 56, 62})


class OccupancyDetector:
    """空场比对：找出“原来没有、现在多出来并停在通道里”的物品。

    YOLO 只认识 80 类常见物体，纸箱、杂物堆等认不出来。这里换个思路：拿一张没有任何
    占用物的“空场”画面当参考，每个采样帧和它做差，差出来的块就是新出现的东西。

    处理流程（每帧）：
    1. 两张图都缩到最长边 480 像素并转灰度、轻微模糊，降低噪声和计算量；
    2. 用光流跟踪参考图上的角点并求单应矩阵，补偿相机轻微晃动；晃动太大直接放弃本帧；
    3. 按亮度分位数校正曝光，再做差得到前景掩码；前景超过画面 14%（如开关灯）放弃本帧；
    4. 把 YOLO 认出的人框从掩码里抠掉——人走来走去不算占用；
    5. 找轮廓，按尺寸、长宽比、填充率过滤掉碎块，留下落在规则区域内的物体；
    6. 能和 YOLO 结果对上类别的（箱子、椅子……）用类别名，对不上的先裁出局部再识别一次，
       仍认不出就记为 ``unknown_object``（界面显示“疑似物品占用”）；
    7. 用模板匹配跟踪上一帧已确认的物体，避免它被人短暂挡住时中断计时。

    Attributes:
        rules: 参与空场比对的规则（事件类型为通道占用、且检测类别含物品类）。
        previous: 每条规则上一帧确认的物体及其灰度小图，用于跟踪。
    """
    def __init__(self, reference: np.ndarray, rules: list[Rule], shape: tuple[int, int]) -> None:
        h, w = shape
        scale = min(1.0, 480 / max(w, h))
        self.size = (max(1, round(w * scale)), max(1, round(h * scale)))
        self.scale_x, self.scale_y = w / self.size[0], h / self.size[1]
        self.reference = self._gray(reference)
        self.features = cv2.goodFeaturesToTrack(self.reference, 240, 0.008, 6)
        self.rules = [r for r in rules if r.enabled and r.event_type == "passage_blocked"
                      and OBJECT_CLASSES.intersection(r.classes)]
        self.kernel = np.ones((3, 3), np.uint8)
        self.previous: dict[int, list[tuple[Detection, np.ndarray]]] = {}

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def detect(
        self, frame: np.ndarray, detections: list[Detection], detector: YoloV8Onnx,
    ) -> dict[int, list[Detection]]:
        """对一帧做空场比对，返回每条规则区域内“多出来的物体”。

        Args:
            frame: 当前 BGR 帧（原始分辨率）。
            detections: 本帧 YOLO 检测结果，用于抠掉行人、给物体贴类别名。
            detector: 检测器；物体认不出类别时裁局部再识别一次。

        Returns:
            ``{规则 ID: [Detection, ...]}``；类别未知的物体 ``class_id`` 为 -1、
            名称为 ``unknown_object``、分数为 0。相机晃动过大、曝光突变等无法可靠比对时返回空字典。
        """
        gray = self._gray(frame)
        reference = self.reference
        valid = np.ones_like(gray, dtype=bool)
        if self.features is not None and len(self.features) >= 12:
            points, status, _ = cv2.calcOpticalFlowPyrLK(reference, gray, self.features, None)
            if points is None or status is None or np.count_nonzero(status) < 8:
                return {}
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, reference, points, None)
            if back is None or back_status is None:
                return {}
            matched = ((status.ravel() == 1) & (back_status.ravel() == 1)
                       & (np.linalg.norm((self.features - back).reshape(-1, 2), axis=1) < 1.5))
            if np.count_nonzero(matched) < 12:
                return {}
            transform, inliers = cv2.findHomography(
                self.features[matched], points[matched], cv2.RANSAC, 1.8)
            if (transform is None or inliers is None or int(inliers.sum()) < 12
                    or np.linalg.norm(transform[:2, 2]) > 0.20 * max(self.size)):
                return {}
            reference = cv2.warpPerspective(reference, transform, self.size)
            valid = cv2.warpPerspective(np.full_like(gray, 255), transform, self.size) == 255
        if not np.any(valid):
            return {}
        # Normalize exposure before computing the foreground mask.
        low_ref, high_ref = np.percentile(reference[valid], (15, 85))
        low, high = np.percentile(gray[valid], (15, 85))
        gain = np.clip((high - low) / max(1, high_ref - low_ref), 0.75, 1.3)
        offset = np.median(gray[valid] - reference[valid] * gain)
        adjusted = (reference * gain + offset).astype(np.float32)
        lower = cv2.erode(adjusted, self.kernel)
        upper = cv2.dilate(adjusted, self.kernel)
        mask = (((gray < lower - 20) | (gray > upper + 20)) & valid).astype(np.uint8)
        if mask.mean() > 0.14:
            return {}
        for det in detections:
            if det.class_id == 0:
                x1, y1, x2, y2 = det.box
                cv2.rectangle(mask, (int(x1 / self.scale_x), int(y1 / self.scale_y)),
                              (int(x2 / self.scale_x), int(y2 / self.scale_y)), 0, -1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        height, width = frame.shape[:2]
        result = {rule.id: [] for rule in self.rules}
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if (w < 9 or h < 12 or w > gray.shape[1] * 0.25 or h > gray.shape[0] * 0.45
                    or not 0.36 < w / h < 2.8
                    or area < max(85, 0.00038 * gray.size, 0.35 * w * h)):
                continue
            box = (x * self.scale_x, y * self.scale_y,
                   (x + w - 1) * self.scale_x, (y + h - 1) * self.scale_y)
            center = (box[0] + box[2]) / (2 * width)
            rules = [rule for rule in self.rules
                     if point_in_polygon(center, box[3] / height, rule.polygon)]
            if not rules:
                continue
            classes = OBJECT_CLASSES.intersection(set().union(*(rule.classes for rule in rules)))
            labels = [d for d in detections if d.class_id in classes]
            min_conf = min(rule.conf_thr for rule in rules)
            if not self._match(box, labels, classes, min_conf):
                labels.extend(self._classify_crop(frame, box, classes, min_conf, detector))
            for rule in rules:
                label = self._match(box, labels, rule.classes, rule.conf_thr)
                result[rule.id].append(Detection(
                    label.class_id if label else -1, label.class_name if label else UNKNOWN_OBJECT,
                    label.score if label else 0.0, label.box if label else box))
        for rule in self.rules:
            hits = result[rule.id]
            for prior, patch in self.previous.get(rule.id, ()):
                tracked = self._match_patch(gray, mask, prior, patch)
                if tracked is None or not point_in_polygon(
                        tracked.bottom_center[0] / width, tracked.bottom_center[1] / height,
                        rule.polygon):
                    continue
                overlaps = [hit for hit in hits if iou(tracked.box, hit.box) >= 0.30]
                if any(hit.class_id >= 0 for hit in overlaps):
                    continue
                hits[:] = [hit for hit in hits if hit not in overlaps]
                hits.append(tracked)
            self.previous[rule.id] = [(hit, self._box_patch(gray, hit.box).copy()) for hit in hits
                                      if hit.class_id >= 0]
        return result

    def _box_patch(self, gray, box):
        x1, y1, x2, y2 = box
        return gray[round(y1 / self.scale_y):round(y2 / self.scale_y),
                    round(x1 / self.scale_x):round(x2 / self.scale_x)]

    def _match_patch(self, gray, mask, prior, patch) -> Detection | None:
        h, w = patch.shape
        if min(w, h) < 10 or patch.std() < 9:
            return None
        x, y = round(prior.box[0] / self.scale_x), round(prior.box[1] / self.scale_y)
        margin = max(9, min(22, w // 3))
        left, top = max(0, x - margin), max(0, y - margin)
        search = gray[top:y + h + margin, left:x + w + margin]
        _, quality, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
        x, y = left + dx, top + dy
        if quality < 0.85 or mask[y:y + h, x:x + w].mean() < 0.18:
            return None
        return Detection(prior.class_id, prior.class_name, prior.score * 0.995,
                         (x * self.scale_x, y * self.scale_y,
                          (x + w) * self.scale_x, (y + h) * self.scale_y))

    @staticmethod
    def _match(box, detections, classes, threshold) -> Detection | None:
        return max(
            (det for det in detections if det.class_id in classes and det.score >= threshold
             and box[0] <= det.center[0] <= box[2] and box[1] <= det.center[1] <= box[3]),
            key=lambda det: det.score, default=None,
        )

    @staticmethod
    def _classify_crop(frame, box, classes, threshold, detector) -> list[Detection]:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        margin = max(x2 - x1, y2 - y1) * 0.65
        left, right = max(0, int(x1 - margin)), min(width, int(x2 + margin + 1))
        top, bottom = max(0, int(y1 - margin)), min(height, int(y2 + margin + 1))
        candidates = detector.detect(frame[top:bottom, left:right], classes=sorted(classes),
                                     conf_thr=threshold)
        return [Detection(det.class_id, det.class_name, det.score,
                          (det.box[0] + left, det.box[1] + top, det.box[2] + left, det.box[3] + top))
                for det in candidates]
