import numpy as np
import pytest

from zhunxun.ai_core.detector import (
    COCO_NAMES,
    SUITCASE_CLASS_ID,
    Detection,
    YoloV8Onnx,
    letterbox,
    nms,
)


def test_coco_names_length():
    assert len(COCO_NAMES) == 80
    assert COCO_NAMES[0] == "person"


def test_letterbox_preserves_aspect_ratio():
    frame = np.zeros((576, 768, 3), dtype=np.uint8)
    padded, ratio, (left, top) = letterbox(frame, 640)
    assert padded.shape == (640, 640, 3)
    assert ratio == pytest.approx(640 / 768)
    assert left == 0
    assert top == 80


def test_letterbox_wide_image():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, ratio, (left, top) = letterbox(frame, 640)
    assert padded.shape == (640, 640, 3)
    assert ratio == pytest.approx(1.0)
    assert (left, top) == (0, 80)


def test_nms_suppresses_overlap():
    boxes = np.array(
        [[0, 0, 100, 100], [10, 10, 110, 110], [200, 200, 300, 300]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, 0.45)
    assert keep == [0, 2]


def test_detection_geometry():
    det = Detection(0, "person", 0.9, (10, 20, 30, 60))
    assert det.center == (20, 40)
    assert det.bottom_center == (20, 60)
    assert det.width == 20 and det.height == 40
    clipped = det.clipped(25, 50)
    assert clipped.box == (10, 20, 24, 49)


def test_decode_preserves_both_halves_of_a_box():
    detector = YoloV8Onnx.__new__(YoloV8Onnx)
    output = np.zeros((1, 84, 100), dtype=np.float32)
    output[0, :4, 0] = (200, 300, 40, 80)
    output[0, 4 + SUITCASE_CLASS_ID, 0] = 0.9

    detections = detector.decode(output, 1.0, (0, 0), original_shape=(640, 640),
                                 conf_thr=0.45, iou_thr=0.45)

    assert [hit.box for hit in detections] == [(180, 260, 220, 340)]


def test_model_detects_person(model_path, sample_frame):
    detector = YoloV8Onnx(model_path, threads=2)
    detections = detector.detect(sample_frame, conf_thr=0.35)
    persons = [d for d in detections if d.class_name == "person"]
    assert persons, "示例帧应至少检测到一个人"
    assert max(d.score for d in persons) > 0.6
    height, width = sample_frame.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det.box
        assert 0 <= x1 < x2 <= width - 1
        assert 0 <= y1 < y2 <= height - 1
