"""自适应关键帧采样。

信息量按交接文档 §6 定义：帧差能量 0.5 + 拉普拉斯清晰度 0.3 + 场景切换 0.2。
低信息量时按 ``fps_min``（默认 1 fps）采样，高信息量时逼近 ``fps_max``
（默认 10 fps）；场景切换额外强制采样一帧。

工程化补充
----------
* 清晰度只在画面有变化时作为「变化信息的可信度」参与，否则一段完全静止
  但很清晰的视频会被抬到 3~4 fps；权重仍是 0.5/0.3/0.2。
* ``info_floor`` 以下视为低负载，直接按 ``fps_min`` 采样，把 CPU 留给真正
  有运动的片段。默认 0.10，可在 config.json 的 ``sampler.info_floor`` 调整。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class SamplerParams:
    """自适应采样参数。

    Attributes:
        fps_min: 画面几乎不变时的采样帧率（省 CPU）。
        fps_max: 画面变化剧烈时的采样帧率。
        diff_thr: 帧差达到这个值时运动分记满分，越小越敏感。
        blur_thr: 拉普拉斯方差达到这个值时清晰度记满分。
        scene_thr: 直方图距离达到这个值时场景切换分记满分。
        force_scene: 场景切换分超过它时立即采样（如开关灯、镜头切换）。
        info_floor: 信息量低于它时按 fps_min 采样。
        thumb_size: 计算帧差和直方图用的缩略图尺寸 (宽, 高)。
    """
    fps_min: float = 1.0
    fps_max: float = 10.0
    diff_thr: float = 0.02
    blur_thr: float = 30.0
    scene_thr: float = 0.5
    force_scene: float = 0.6
    info_floor: float = 0.10
    thumb_size: tuple[int, int] = (96, 72)  # (w, h)

    def __post_init__(self) -> None:
        if self.fps_min <= 0 or self.fps_max <= 0:
            raise ValueError("fps_min / fps_max 必须 > 0")
        if self.fps_min > self.fps_max:
            raise ValueError("fps_min 不能大于 fps_max")
        if self.diff_thr <= 0 or self.blur_thr <= 0:
            raise ValueError("diff_thr / blur_thr 必须 > 0")
        if not 0.0 <= self.info_floor < 1.0:
            raise ValueError("info_floor 必须在 [0,1) 内")

    @property
    def min_interval(self) -> float:
        """两次采样的最短间隔（秒），即 1 / fps_max。"""
        return 1.0 / self.fps_max

    @property
    def max_interval(self) -> float:
        """两次采样的最长间隔（秒），即 1 / fps_min。"""
        return 1.0 / self.fps_min


@dataclass(frozen=True)
class FrameFeatures:
    """一帧的信息量特征及据此算出的目标采样帧率。

    信息量 = 0.5 × 运动分 + 0.3 × 清晰度分 × 变化程度 + 0.2 × 场景切换分，范围 0~1；
    信息量越高，target_fps 越接近 fps_max。
    """
    diff: float          # 帧差能量（0~1 的灰度平均绝对差）
    blur: float          # 拉普拉斯方差，越大越清晰
    scene: float         # 直方图距离，0~1，越大越像切场景
    motion_score: float
    clarity_score: float
    scene_score: float
    info: float
    target_fps: float

    def as_dict(self) -> dict[str, float]:
        """转成字典（数值四舍五入），用于日志和调试输出。"""
        return {
            "diff": round(self.diff, 5),
            "blur": round(self.blur, 2),
            "scene": round(self.scene, 4),
            "motion_score": round(self.motion_score, 4),
            "clarity_score": round(self.clarity_score, 4),
            "scene_score": round(self.scene_score, 4),
            "info": round(self.info, 4),
            "target_fps": round(self.target_fps, 2),
        }


@dataclass(frozen=True)
class SampleDecision:
    """采样器对一帧的决定。

    Attributes:
        should_sample: 这一帧是否送去检测。
        ts: 帧时间（秒）。
        frame_no: 帧序号。
        features: 这一帧的信息量特征。
        reason: 原因：first（首帧）/ scene（场景切换）/ interval（到了采样间隔）/
            seek（时间戳回退）/ skip（跳过）。
    """
    should_sample: bool
    ts: float
    frame_no: int
    features: FrameFeatures
    reason: str  # first / scene / interval / skip


@dataclass
class SamplerStats:
    """采样统计：总帧数、采样帧数、信息量与目标帧率累计值、各原因的采样次数。"""
    frames: int = 0
    sampled: int = 0
    info_sum: float = 0.0
    target_fps_sum: float = 0.0
    reasons: dict[str, int] = field(default_factory=dict)

    @property
    def sample_ratio(self) -> float:
        """实际采样帧数占总帧数的比例。"""
        return self.sampled / self.frames if self.frames else 0.0

    @property
    def avg_info(self) -> float:
        """全片平均信息量（0~1）。"""
        return self.info_sum / self.frames if self.frames else 0.0

    @property
    def avg_target_fps(self) -> float:
        """全片平均目标采样帧率。"""
        return self.target_fps_sum / self.frames if self.frames else 0.0


class AdaptiveSampler:
    """逐帧喂入，返回是否抽这一帧。"""

    def __init__(self, params: SamplerParams | None = None) -> None:
        self.params = params or SamplerParams()
        self._prev_thumb: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None
        self._last_sample_ts: float = float("-inf")
        self._frame_no: int = -1
        self.stats = SamplerStats()

    def reset(self) -> None:
        """清空上一帧缓存和统计，处理新视频前调用。"""
        self._prev_thumb = None
        self._prev_hist = None
        self._last_sample_ts = float("-inf")
        self._frame_no = -1
        self.stats = SamplerStats()

    # ------------------------------------------------------------------ 特征
    def _features(self, frame: np.ndarray) -> FrameFeatures:
        p = self.params
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, p.thumb_size, interpolation=cv2.INTER_AREA)

        if self._prev_thumb is None:
            diff = 0.0
        else:
            diff = float(np.mean(cv2.absdiff(thumb, self._prev_thumb))) / 255.0

        hist = cv2.calcHist([thumb], [0], None, [32], [0, 256])
        hist = cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1).flatten()
        if self._prev_hist is None:
            scene = 0.0
        else:
            scene = float(0.5 * np.sum(np.abs(hist - self._prev_hist)))

        blur = float(cv2.Laplacian(self._blur_gray(gray), cv2.CV_64F).var())

        motion_score = min(diff / p.diff_thr, 1.0)
        clarity_score = min(blur / p.blur_thr, 1.0)
        scene_score = min(scene / p.scene_thr, 1.0)

        # 清晰度只在画面有变化时作为「变化信息的可信度」参与，否则一段
        # 完全静止但很清晰的视频会被抬到 3~4 fps。权重仍是 0.5/0.3/0.2。
        dynamic = max(motion_score, scene_score)
        info = 0.5 * motion_score + 0.3 * clarity_score * dynamic + 0.2 * scene_score
        if dynamic < 0.05:
            info = min(info, 0.02)

        # info_floor 以下视为「低负载」：按 fps_min 采样，避免弱运动视频
        # 也长期跑到 3~4 fps，把 CPU 预算留给真正有变化的片段。
        span = max(1e-9, 1.0 - p.info_floor)
        effective = float(np.clip((info - p.info_floor) / span, 0.0, 1.0))
        target_fps = p.fps_min + (p.fps_max - p.fps_min) * effective

        self._prev_thumb = thumb
        self._prev_hist = hist
        return FrameFeatures(
            diff=diff,
            blur=blur,
            scene=scene,
            motion_score=motion_score,
            clarity_score=clarity_score,
            scene_score=scene_score,
            info=float(np.clip(info, 0.0, 1.0)),
            target_fps=target_fps,
        )

    def _blur_gray(self, gray: np.ndarray) -> np.ndarray:
        """清晰度在 320 宽的灰度图上算即可，比全分辨率快 4~6 倍。"""
        height, width = gray.shape[:2]
        if width <= 320:
            return gray
        target_h = max(1, round(height * 320 / width))
        return cv2.resize(gray, (320, target_h), interpolation=cv2.INTER_AREA)

    # ------------------------------------------------------------------ 主入口
    def update(self, ts: float, frame: np.ndarray, *, frame_no: int | None = None) -> SampleDecision:
        """输入一帧，判断要不要送去检测。

        规则：首帧必采；场景突变（如开关灯）立即采；否则距离上次采样超过
        ``1 / target_fps`` 才采，target_fps 随画面信息量在 fps_min~fps_max 之间变化。
        这样静止画面每秒只检测 1 帧，有人走动时最多 10 帧，省下大量推理时间。

        Args:
            ts: 帧时间（秒）。
            frame: BGR 帧。
            frame_no: 帧序号；不传则内部自增。

        Returns:
            采样决定（含特征和原因）。

        Raises:
            ValueError: 输入空帧。
        """
        if frame is None or frame.size == 0:
            raise ValueError("采样器收到空帧")
        self._frame_no += 1
        frame_no = self._frame_no if frame_no is None else int(frame_no)
        features = self._features(frame)

        self.stats.frames += 1
        self.stats.info_sum += features.info
        self.stats.target_fps_sum += features.target_fps

        elapsed = ts - self._last_sample_ts
        reason = "skip"
        should = False

        if self._last_sample_ts == float("-inf"):
            should, reason = True, "first"
        elif features.scene_score >= self.params.force_scene and elapsed >= self.params.min_interval:
            should, reason = True, "scene"
        elif elapsed >= 1.0 / features.target_fps - 1e-9:
            should, reason = True, "interval"
        # 时间戳回退（seek/坏时间戳）时强制重采，防止长时间不采样。
        elif elapsed < 0:
            should, reason = True, "seek"

        if should:
            self._last_sample_ts = ts
            self.stats.sampled += 1
        self.stats.reasons[reason] = self.stats.reasons.get(reason, 0) + 1

        return SampleDecision(
            should_sample=should,
            ts=ts,
            frame_no=frame_no,
            features=features,
            reason=reason,
        )

    @property
    def last_sample_ts(self) -> float:
        """上一次采样的时间（秒），还没采样过时为负无穷。"""
        return self._last_sample_ts
