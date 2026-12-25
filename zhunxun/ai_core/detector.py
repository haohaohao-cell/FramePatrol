"""YOLOv8n ONNX 推理：letterbox 预处理、输出解码、类别过滤、NMS。

模型约定
--------
* 输入：``images``，NCHW float32，默认 1x3x640x640，RGB、0~1。
* 输出：``output0``，通常为 ``1x84x8400``（4 个框参数 + 80 类分数，
  YOLOv8 没有单独 objectness）。本模块也兼容转置后的 ``1x8400x84``
  与 YOLOv5 风格的 ``1x85xN``（第 4 列是 objectness）。

坐标
----
对外返回的 ``Detection.box`` 一律是**原图像素坐标** ``(x1, y1, x2, y2)``。
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..logger import get_logger

logger = get_logger("ai_core.detector")

# COCO 80 类，索引必须与模型训练时一致。
COCO_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

# 本项目关心的类别（交接文档 §3）。detector 默认只保留这些类。
SUITCASE_CLASS_ID = 28

KEEP_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    24: "backpack",
    26: "handbag",
    SUITCASE_CLASS_ID: "suitcase",
    56: "chair",
    62: "tv",
}


@dataclass(frozen=True)
class Detection:
    """一个检测框。"""

    class_id: int
    class_name: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2（原图像素）

    @property
    def width(self) -> float:
        """检测框宽度（像素），坐标异常时不小于 0。"""
        return max(0.0, self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        """检测框高度（像素），坐标异常时不小于 0。"""
        return max(0.0, self.box[3] - self.box[1])

    @property
    def center(self) -> tuple[float, float]:
        """检测框中心点 (x, y)。"""
        return ((self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """目标与地面接触点，ROI 命中用这个点比中心点更合理。"""
        return ((self.box[0] + self.box[2]) / 2.0, self.box[3])

    def as_dict(self) -> dict[str, object]:
        """转成可写 JSON 的字典：分数保留 4 位、坐标保留 1 位小数。"""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "score": round(float(self.score), 4),
            "box": [round(float(v), 1) for v in self.box],
        }

    def clipped(self, width: int, height: int) -> Detection:
        """把检测框裁到画面范围内，返回新的 Detection（原对象不变）。

        Args:
            width: 画面宽度（像素）。
            height: 画面高度（像素）。
        """
        x1, y1, x2, y2 = self.box
        return Detection(
            self.class_id,
            self.class_name,
            self.score,
            (
                float(np.clip(x1, 0, width - 1)),
                float(np.clip(y1, 0, height - 1)),
                float(np.clip(x2, 0, width - 1)),
                float(np.clip(y2, 0, height - 1)),
            ),
        )


def letterbox(
    image: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """等比缩放 + 灰边填充，返回 (图像, 缩放比, (左填充, 上填充))。"""
    if isinstance(new_shape, int):
        new_w = new_h = int(new_shape)
    else:
        new_h, new_w = int(new_shape[0]), int(new_shape[1])

    h, w = image.shape[:2]
    ratio = min(new_w / w, new_h / h)
    resized_w, resized_h = round(w * ratio), round(h * ratio)
    resized_w = max(1, min(resized_w, new_w))
    resized_h = max(1, min(resized_h, new_h))

    if (resized_w, resized_h) != (w, h):
        interp = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
        image = cv2.resize(image, (resized_w, resized_h), interpolation=interp)

    pad_w = new_w - resized_w
    pad_h = new_h - resized_h
    left, top = pad_w // 2, pad_h // 2
    right, bottom = pad_w - left, pad_h - top
    if any((left, top, right, bottom)):
        image = cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
        )
    return image, ratio, (left, top)


def nms(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45
) -> list[int]:
    """纯 numpy NMS，返回保留下标。boxes 为 xyxy。"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        order = rest[iou <= iou_threshold]
    return keep


class YoloV8Onnx:
    """线程内复用的 ONNX Runtime 会话；非线程安全，每个推理线程一个实例。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: int = 640,
        conf_thr: float = 0.25,
        iou_thr: float = 0.45,
        providers: Sequence[str] | None = None,
        threads: int = 2,
        warmup: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        requested = list(providers or ["CPUExecutionProvider"])
        available = set(ort.get_available_providers())
        usable = [p for p in requested if p in available]
        if not usable:
            logger.warning("请求的 providers %s 均不可用，回退 CPUExecutionProvider", requested)
            usable = ["CPUExecutionProvider"]
        elif usable != requested:
            logger.warning("部分 provider 不可用，实际使用 %s", usable)

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3

        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=usable
            )
        except Exception as exc:  # onnxruntime 的异常类型随版本变化
            raise RuntimeError(f"加载 ONNX 模型失败: {self.model_path}: {exc}") from exc

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        shape = self.session.get_inputs()[0].shape
        model_h = shape[2] if len(shape) > 2 and isinstance(shape[2], int) else None
        model_w = shape[3] if len(shape) > 3 and isinstance(shape[3], int) else None
        if model_h and model_w and model_h == model_w:
            self.input_size = int(model_h)
            if input_size != self.input_size:
                logger.warning(
                    "配置 input_size=%s 与模型输入 %s 不一致，以模型为准",
                    input_size,
                    self.input_size,
                )
        else:
            self.input_size = int(input_size)

        self.conf_thr = float(conf_thr)
        self.iou_thr = float(iou_thr)
        self.providers = self.session.get_providers()
        self.inference_count = 0
        self.inference_seconds = 0.0

        if warmup:
            self.warmup()

        logger.info(
            "模型已加载: %s | input=%dx%d | providers=%s | threads=%d",
            self.model_path.name,
            self.input_size,
            self.input_size,
            ",".join(self.providers),
            options.intra_op_num_threads,
        )

    # ------------------------------------------------------------------ 推理
    def warmup(self) -> None:
        """用一张全黑输入跑一次推理，让 onnxruntime 提前分配内存，避免第一帧计时偏慢。"""
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run(self.output_names, {self.input_name: dummy})

    def preprocess(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[int, int]]:
        """把 OpenCV 读到的 BGR 帧转成模型输入。

        步骤：letterbox 等比缩放并补灰边到 ``input_size`` 正方形 → BGR 转 RGB →
        归一化到 0~1 → HWC 转 NCHW。

        Args:
            frame: BGR 图像，形状 (H, W, 3)。

        Returns:
            ``(blob, ratio, pad)``：模型输入 (1, 3, S, S)、缩放比例、左/上补边像素，
            后两个用于把检测框还原回原图坐标。

        Raises:
            ValueError: 输入帧为空。
        """
        if frame is None or frame.size == 0:
            raise ValueError("输入帧为空")
        padded, ratio, pad = letterbox(frame, self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(blob), ratio, pad

    def decode(
        self,
        output: np.ndarray,
        ratio: float,
        pad: tuple[int, int],
        *,
        original_shape: tuple[int, int],
        conf_thr: float | None = None,
        iou_thr: float | None = None,
        classes: Iterable[int] | None = None,
    ) -> list[Detection]:
        """把模型原始输出解码成原图坐标的 Detection 列表。"""
        conf_thr = self.conf_thr if conf_thr is None else float(conf_thr)
        iou_thr = self.iou_thr if iou_thr is None else float(iou_thr)
        class_filter = set(classes) if classes is not None else set(KEEP_CLASSES)

        pred = np.asarray(output)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2:
            raise ValueError(f"无法识别的模型输出形状: {output.shape}")

        # 统一成 (N, 4 + classes) 或 (N, 5 + classes)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        ncols = pred.shape[1]
        if ncols == 4 + len(COCO_NAMES):
            boxes_raw = pred[:, :4]
            class_scores = pred[:, 4:]
            scores = class_scores.max(axis=1)
            class_ids = class_scores.argmax(axis=1)
        elif ncols == 5 + len(COCO_NAMES):
            boxes_raw = pred[:, :4]
            objectness = pred[:, 4]
            class_scores = pred[:, 5:]
            class_ids = class_scores.argmax(axis=1)
            scores = objectness * class_scores[np.arange(len(pred)), class_ids]
        else:
            raise ValueError(
                f"模型输出列数 {ncols} 不匹配 COCO 80 类（期望 84 或 85）"
            )

        mask = scores >= conf_thr
        if class_filter:
            mask &= np.isin(class_ids, list(class_filter))
        elif classes is not None:
            # 显式传入空列表表示「不要任何类别」。
            return []
        if not np.any(mask):
            return []

        boxes = boxes_raw[mask].astype(np.float32, copy=True)
        scores = scores[mask].astype(np.float32, copy=True)
        class_ids = class_ids[mask].astype(np.int32, copy=True)

        # cx, cy, w, h -> x1, y1, x2, y2（letterbox 坐标系）
        cx, cy, bw, bh = boxes.T.copy()
        boxes[:, 0] = cx - bw / 2
        boxes[:, 1] = cy - bh / 2
        boxes[:, 2] = cx + bw / 2
        boxes[:, 3] = cy + bh / 2

        # 去掉灰边并缩放回原图
        left, top = pad
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / max(ratio, 1e-9)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / max(ratio, 1e-9)
        height, width = original_shape
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height - 1)

        detections: list[Detection] = []
        for class_id in np.unique(class_ids):
            indices = np.where(class_ids == class_id)[0]
            keep_local = nms(boxes[indices], scores[indices], iou_thr)
            for local in keep_local:
                index = int(indices[local])
                x1, y1, x2, y2 = (float(v) for v in boxes[index])
                if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                    continue
                detections.append(
                    Detection(
                        class_id=int(class_id),
                        class_name=COCO_NAMES[int(class_id)]
                        if 0 <= int(class_id) < len(COCO_NAMES)
                        else str(int(class_id)),
                        score=float(scores[index]),
                        box=(x1, y1, x2, y2),
                    )
                )
        detections.sort(key=lambda det: det.score, reverse=True)
        return detections

    def detect(
        self,
        frame: np.ndarray,
        *,
        conf_thr: float | None = None,
        iou_thr: float | None = None,
        classes: Iterable[int] | None = None,
    ) -> list[Detection]:
        """单帧推理。"""
        started = time.perf_counter()
        blob, ratio, pad = self.preprocess(frame)
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        self.inference_count += 1
        self.inference_seconds += time.perf_counter() - started
        return self.decode(
            outputs[0],
            ratio,
            pad,
            original_shape=frame.shape[:2],
            conf_thr=conf_thr,
            iou_thr=iou_thr,
            classes=classes,
        )

    # ------------------------------------------------------------------ 统计
    @property
    def avg_inference_ms(self) -> float:
        """到目前为止单帧推理的平均耗时（毫秒），还没推理过时为 0。"""
        if self.inference_count == 0:
            return 0.0
        return self.inference_seconds * 1000.0 / self.inference_count
