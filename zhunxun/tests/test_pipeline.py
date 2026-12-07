from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pytest

from zhunxun.ai_core.detector import Detection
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


def test_pipeline_rejects_missing_video(tmp_path):
    db = Database(tmp_path / "zhunxun.db")
    try:
        pipeline = VideoPipeline(db, FakeDetector(), [], data_dir=tmp_path / "data")
        with pytest.raises(PipelineError):
            pipeline.run(tmp_path / "missing.mp4")
    finally:
        db.close()
