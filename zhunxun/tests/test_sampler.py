import numpy as np
import pytest

from zhunxun.ai_core.sampler import AdaptiveSampler, SamplerParams


def _static_frame(value=100):
    return np.full((240, 320, 3), value, dtype=np.uint8)


def test_sampler_params_validation():
    with pytest.raises(ValueError):
        SamplerParams(fps_min=10, fps_max=1)
    with pytest.raises(ValueError):
        SamplerParams(fps_min=0)
    with pytest.raises(ValueError):
        SamplerParams(info_floor=1.0)


def test_static_video_drops_to_fps_min():
    sampler = AdaptiveSampler(SamplerParams(fps_min=1, fps_max=10))
    frame = _static_frame()
    decisions = [sampler.update(i / 10.0, frame, frame_no=i) for i in range(30)]
    assert decisions[0].should_sample
    assert 2 <= sampler.stats.sampled <= 4
    assert all(1.0 <= d.features.target_fps <= 10.0 for d in decisions)


def test_motion_increases_sampling_rate():
    rng = np.random.default_rng(7)
    static = AdaptiveSampler(SamplerParams())
    moving = AdaptiveSampler(SamplerParams())
    for i in range(30):
        static.update(i / 10.0, _static_frame(), frame_no=i)
        moving.update(
            i / 10.0, rng.integers(0, 256, (240, 320, 3), dtype=np.uint8), frame_no=i
        )
    assert moving.stats.sampled > static.stats.sampled
    assert moving.stats.avg_target_fps > static.stats.avg_target_fps


def test_scene_cut_forces_sample():
    sampler = AdaptiveSampler(SamplerParams(fps_min=1, fps_max=10))
    for i in range(15):
        sampler.update(i / 10.0, _static_frame(100), frame_no=i)
    decision = sampler.update(1.5, _static_frame(255), frame_no=15)
    assert decision.should_sample
    assert decision.reason == "scene"
    assert decision.features.scene_score >= 0.6


def test_timestamp_rewind_forces_sample():
    sampler = AdaptiveSampler(SamplerParams())
    sampler.update(5.0, _static_frame(), frame_no=0)
    decision = sampler.update(1.0, _static_frame(), frame_no=1)
    assert decision.should_sample
    assert decision.reason == "seek"


def test_reset_clears_state():
    sampler = AdaptiveSampler()
    for i in range(5):
        sampler.update(i / 10.0, _static_frame(), frame_no=i)
    sampler.reset()
    assert sampler.stats.frames == 0
    decision = sampler.update(0.0, _static_frame(), frame_no=0)
    assert decision.reason == "first"
