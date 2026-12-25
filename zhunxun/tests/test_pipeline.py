from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pytest

from zhunxun.ai_core.detector import SUITCASE_CLASS_ID, Detection
from zhunxun.ai_core.pipeline import PipelineError, VideoPipeline
from zhunxun.ai_core.rule_engine import Rule
from zhunxun.ai_core.sampler import SamplerParams
from zhunxun.storage import Database


class FakeDetector:
    """不依赖 ONNX 的假检测器：亮帧返回一个人，暗帧返回空。"""

    model_path = Path("fake.onnx")
    providers: ClassVar[Sequence[str]] = ["CPUExecutionProvider"]

    def detect(self, frame):
        if float(frame.mean()) < 60:
            return []
        h, w = frame.shape[:2]
        return [Detection(0, "person", 0.9, (w * 0.3, h * 0.2, w * 0.7, h * 0.9))]


def _write_video(path: Path, *, frames=80, fps=10, size=(320, 240)) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size
    )
    if not writer.isOpened():
        pytest.skip("当前环境无法创建测试视频")
    for index in range(frames):
        image = np.full((size[1], size[0], 3), 120, dtype=np.uint8)
        cv2.rectangle(image, (100, 80), (180, 200), (180, 180, 180), -1)
        writer.write(image)
    writer.release()


def test_pipeline_end_to_end_with_fake_detector(tmp_path):
    video_path = tmp_path / "sample.avi"
    _write_video(video_path, frames=80, fps=10)

    rules = [
        Rule(
            id=1,
            name="测试通道",
            event_type="passage_blocked",
            classes=frozenset({0}),
            polygon=((0.2, 0.2), (0.8, 0.2), (0.8, 1.0), (0.2, 1.0)),
            dwell_s=1.0,
            conf_thr=0.4,
            cooldown_s=0.0,
            severity="high",
        )
    ]

    data_dir = tmp_path / "data"
    db = Database(tmp_path / "zhunxun.db")
    try:
        pipeline = VideoPipeline(
            db,
            FakeDetector(),
            rules,
            data_dir=data_dir,
            sampler_params=SamplerParams(fps_min=1, fps_max=10),
        )
        stats = pipeline.run(video_path)
        assert stats.frames_total == 80
        assert stats.frames_sampled >= 1
        assert stats.events_total == 1
        assert stats.evidence_total == 1
        assert stats.throughput_x > 0

        video = db.get_video(stats.video_id)
        assert video["status"] == "done"
        assert video["duration"] == pytest.approx(8.0)

        events = db.list_events(stats.video_id)
        assert len(events) == 1
        event = events[0]
        assert event["rule_id"] == 1
        assert event["duration"] >= 1.0

        evidence = db.list_evidence(int(event["id"]))
        assert len(evidence) == 1
        thumb = data_dir / evidence[0]["thumb_path"]
        assert thumb.is_file()
        assert thumb.stat().st_size > 0
    finally:
        db.close()


def test_pipeline_reuses_video_id_and_supports_cancel(tmp_path):
    from zhunxun.ai_core.pipeline import PipelineCancelled

    video_path = tmp_path / "sample.avi"
    _write_video(video_path, frames=40, fps=10)
    rules = [Rule(id=1, name="r", event_type="passage_blocked", classes=frozenset({0}),
                  polygon=((0, 0), (1, 0), (1, 1)), dwell_s=1.0, conf_thr=0.4,
                  cooldown_s=0.0, severity="high")]
    db = Database(tmp_path / "zhunxun.db")
    try:
        vid = db.insert_video(str(video_path), status="pending")
        pipeline = VideoPipeline(db, FakeDetector(), rules, data_dir=tmp_path / "data")
        stats = pipeline.run(video_path, video_id=vid)
        assert stats.video_id == vid
        assert db.count("videos") == 1  # 不重复建记录
        assert db.get_video(vid)["status"] == "done"

        vid2 = db.insert_video(str(video_path), status="pending")
        with pytest.raises(PipelineCancelled):
            pipeline.run(video_path, video_id=vid2, should_stop=lambda: True)
        assert db.get_video(vid2)["status"] == "cancelled"
    finally:
        db.close()


@pytest.mark.parametrize('actual,declared,limit,success', [
    (0, 0, None, False), (0, 80, None, False), (16, 80, None, False),
    (79, 80, None, True), (80, 0, None, True), (80, 80, 2.0, True),
    (12, 80, 4.0, False), (20, 80, 2.0, True),
])
def test_decode_end_conditions(tmp_path, monkeypatch, actual, declared, limit, success):
    """用可控视频头验证提前 EOF、索引误差、未知长度和用户主动限时。"""
    from zhunxun.tests.test_rule_engine import _rule
    path = tmp_path / 'mock.avi'
    path.touch()
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    stream = iter([frame] * actual)

    class Capture:
        def isOpened(self):
            return True

        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_WIDTH: 80, cv2.CAP_PROP_FRAME_HEIGHT: 60,
                    cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_COUNT: declared}[prop]

        def read(self):
            value = next(stream, None)
            return value is not None, value

        def release(self):
            pass

    monkeypatch.setattr(cv2, 'VideoCapture', lambda *args: Capture())
    progress = []
    with Database(tmp_path / 'eof.db') as db:
        pipeline = VideoPipeline(db, FakeDetector(), [_rule()], data_dir=tmp_path,
                                 progress_cb=lambda p, ts: progress.append(p))
        if success:
            result = pipeline.run(path, max_seconds=limit)
            assert result.processed_s == pytest.approx(min(actual / 10, limit or actual / 10))
            assert db.get_video(1)['status'] == 'done' and progress[-1] == 1
        else:
            with pytest.raises(PipelineError, match='解码提前中断'):
                pipeline.run(path, max_seconds=limit)
            assert db.get_video(1)['status'] == 'failed'
            assert max(progress) < 1 and db.get_video(1)['progress'] < 1


def test_pipeline_rejects_missing_video(tmp_path):
    db = Database(tmp_path / "zhunxun.db")
    try:
        pipeline = VideoPipeline(db, FakeDetector(), [], data_dir=tmp_path / "data")
        with pytest.raises(PipelineError):
            pipeline.run(tmp_path / "missing.mp4")
    finally:
        db.close()


def test_suitcase_crop_maps_hits_and_rejects_boxes_outside_polygon(tmp_path):
    class CropDetector:
        def detect(self, frame, *, classes):
            assert classes == [SUITCASE_CLASS_ID]
            assert frame.shape[0] < 200 and frame.shape[1] < 200
            return [
                Detection(SUITCASE_CLASS_ID, "suitcase", 0.8, (30, 25, 54, 55)),
                Detection(SUITCASE_CLASS_ID, "suitcase", 0.9, (5, 20, 13, 40)),
            ]

    rule = Rule(id=1, name="r", event_type="passage_blocked",
                classes=frozenset({SUITCASE_CLASS_ID}),
                polygon=((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)),
                dwell_s=1.0, conf_thr=0.45, cooldown_s=0.0, severity="high")
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    hits = [Detection(SUITCASE_CLASS_ID, "suitcase", 0.3, (68, 55, 92, 85))]
    with Database(tmp_path / "zhunxun.db") as db:
        pipeline = VideoPipeline(db, CropDetector(), [rule], data_dir=tmp_path)
        pipeline._detect_suitcases(frame, hits, {(38, 30, 162, 170): [rule.polygon]})

    assert hits == [Detection(SUITCASE_CLASS_ID, "suitcase", 0.8, (68, 55, 92, 85))]


def test_tile_scan_is_off_by_default_and_can_be_enabled(tmp_path):
    """切块扫描很慢，默认关闭：只有显式打开时才会对行李箱区域额外推理。"""

    class CountingDetector(FakeDetector):
        def __init__(self):
            self.calls = 0

        def detect(self, frame, **kwargs):
            self.calls += 1
            return super().detect(frame)

    video_path = tmp_path / "tile.avi"
    _write_video(video_path, frames=30, fps=10)
    rule = Rule(id=1, name="箱子通道", event_type="passage_blocked",
                classes=frozenset({0, SUITCASE_CLASS_ID}),
                polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
                dwell_s=1.0, conf_thr=0.4, cooldown_s=0.0, severity="high")

    calls = {}
    for tile_scan in (False, True):
        detector = CountingDetector()
        with Database(tmp_path / f"tile_{tile_scan}.db") as db:
            pipeline = VideoPipeline(db, detector, [rule], data_dir=tmp_path / str(tile_scan),
                                     sampler_params=SamplerParams(fps_min=2, fps_max=2),
                                     save_evidence=False, tile_scan=tile_scan)
            stats = pipeline.run(video_path)
        calls[tile_scan] = (detector.calls, stats.frames_sampled)

    off_calls, sampled = calls[False]
    on_calls, _ = calls[True]
    assert off_calls == sampled
    assert on_calls > off_calls


def test_empty_reference_adds_unknown_occupancy_and_rejects_exposure_changes(tmp_path):
    class NoClassDetector(FakeDetector):
        def detect(self, frame, **kwargs):
            return []

    path = tmp_path / "occupancy.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    if not writer.isOpened():
        pytest.skip("当前环境无法创建测试视频")
    reference = np.full((240, 320, 3), 110, np.uint8)
    bright = np.full_like(reference, 140)
    occupied = bright.copy()
    cv2.rectangle(occupied, (134, 114), (178, 180), (60, 60, 60), -1)
    for frame in [bright] * 20 + [occupied] * 45 + [bright] * 30:
        writer.write(frame)
    writer.release()

    rule = Rule(id=1, name="occupancy", event_type="passage_blocked",
                classes=frozenset({SUITCASE_CLASS_ID}),
                polygon=((0.2, 0.2), (0.8, 0.2), (0.8, 0.95), (0.2, 0.95)),
                dwell_s=2.0, conf_thr=0.55, cooldown_s=0, severity="high")
    with Database(tmp_path / "test.db") as db:
        pipeline = VideoPipeline(db, NoClassDetector(), [rule], data_dir=tmp_path)
        stats = pipeline.run(path, empty_reference=reference)
        event, = db.list_events(stats.video_id)
        assert event["object_name"] == "unknown_object"
        assert 2 <= event["start_ts"] <= 3
        assert 5 <= event["end_ts"] < 6.5
