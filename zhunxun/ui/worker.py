"""视频处理后台线程。

SQLite 连接不能跨线程共用，所以线程内自己打开一个连接（WAL 模式下
与界面线程的只读查询互不阻塞）。界面只通过 Qt 信号拿进度与结果。
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from ..logger import get_logger

logger = get_logger("ui.worker")


class VideoProcessWorker(QThread):
    """在后台跑一段视频的完整流水线。"""

    progress = Signal(float, float, float)  # 进度 0~1、当前视频时间戳、预计剩余秒数
    succeeded = Signal(dict)  # RunStats.as_dict()
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        *,
        db_path: str | Path,
        config: dict[str, Any],
        rules: list[dict[str, Any]],
        video_path: str,
        video_id: int,
        max_gap_s: float = 2.5,
        empty_reference: str | None = None,
        use_first_frame_reference: bool = False,
        tile_scan: bool = False,
        parent=None,
    ) -> None:
        """准备一次后台分析任务。

        Args:
            db_path: 数据库路径；线程内自己打开连接。
            config: 当前配置。
            rules: 本次勾选的规则（字典形式，含 ``db_id``）。
            video_path: 视频文件路径。
            video_id: 已插入 videos 表的记录 ID。
            max_gap_s: 目标离开判定间隔（秒）。
            empty_reference: 空场图片（base64 编码的 JPEG），None 表示未指定。
            use_first_frame_reference: 未指定空场图片时，是否用视频首帧当空场。
            tile_scan: 是否切块扫描小箱子（慢，见 ``VideoPipeline``）。
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self.tile_scan = tile_scan
        self.db_path = str(db_path)
        self.config = config
        self.rules = rules
        self.video_path = video_path
        self.video_id = video_id
        self.max_gap_s = max_gap_s
        self.empty_reference = empty_reference
        self.use_first_frame_reference = use_first_frame_reference
        self._stop = False
        self._started_at = 0.0

    def stop(self) -> None:
        """请求取消；流水线在处理下一帧前检查该标志并安全退出。"""
        self._stop = True

    def run(self) -> None:  # noqa: D401 - QThread 入口
        """线程入口：加载模型、打开独立的数据库连接、运行流水线，并通过信号回报结果。

        SQLite 连接不能跨线程共用，所以这里自己打开一个。成功发 ``succeeded``，
        取消发 ``cancelled``，出错发 ``failed``（同时写日志），界面线程据此更新状态。
        """
        import time

        from ..ai_core.detector import YoloV8Onnx
        from ..ai_core.pipeline import PipelineCancelled, VideoPipeline
        from ..ai_core.rule_engine import parse_rules
        from ..ai_core.sampler import SamplerParams
        from ..config import data_dir, model_path
        from ..storage import Database

        self._started_at = time.perf_counter()
        db = None
        try:
            # 先打开工作线程独立连接，空场解码或模型加载失败时也能回填失败状态。
            db = Database(self.db_path)
            reference = None
            if self.empty_reference:
                import cv2
                import numpy as np

                data = np.frombuffer(base64.b64decode(self.empty_reference, validate=True), np.uint8)
                reference = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if reference is None:
                    raise ValueError("空场参考图片无法读取")
            rules = parse_rules(self.rules)
            cfg_model = self.config["model"]
            cfg_sampler = self.config["sampler"]
            detector = YoloV8Onnx(
                model_path(self.config),
                input_size=int(cfg_model["input_size"]),
                conf_thr=float(cfg_model["conf_thr"]),
                iou_thr=float(cfg_model["iou_thr"]),
                providers=cfg_model["providers"],
                threads=int(cfg_model["threads"]),
            )
            rechecker = None
            cfg_re = self.config.get("recheck", {})
            if cfg_re.get("enable", True):
                from ..ai_core.recheck import RecheckParams, Rechecker

                rechecker = Rechecker(detector, RecheckParams(
                    conf_low=float(cfg_re.get("conf_low", 0.25)),
                    conf_high=float(cfg_re.get("conf_high", 0.45)),
                    expand=float(cfg_re.get("expand", 1.6))))

            def on_progress(progress: float, ts: float) -> None:
                elapsed = time.perf_counter() - self._started_at
                eta = elapsed * (1.0 - progress) / progress if progress > 0.01 else -1.0
                self.progress.emit(float(progress), float(ts), float(eta))

            pipeline = VideoPipeline(
                db,
                detector,
                rules,
                data_dir=data_dir(self.config),
                sampler_params=SamplerParams(
                    fps_min=float(cfg_sampler["fps_min"]),
                    fps_max=float(cfg_sampler["fps_max"]),
                    diff_thr=float(cfg_sampler["diff_thr"]),
                    blur_thr=float(cfg_sampler["blur_thr"]),
                    info_floor=float(cfg_sampler.get("info_floor", 0.10)),
                ),
                max_gap_s=self.max_gap_s,
                progress_cb=on_progress,
                rechecker=rechecker,
                tile_scan=self.tile_scan,
            )
            stats = pipeline.run(
                self.video_path,
                video_id=self.video_id,
                should_stop=lambda: self._stop,
                saved_rule_ids={rule["name"]: rule["db_id"] for rule in self.rules},
                empty_reference=reference,
                use_first_frame_reference=self.use_first_frame_reference,
            )
            self.succeeded.emit(stats.as_dict())
        except PipelineCancelled:
            self.cancelled.emit()
        except Exception as exc:  # 任何异常都回传界面，不让线程静默死掉
            logger.exception("后台处理失败")
            if db is not None:
                try:
                    db.update_video(self.video_id, status="failed")
                except Exception:
                    pass
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if db is not None:
                db.close()
