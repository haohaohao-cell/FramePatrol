"""帧巡（FramePatrol）——离线视频事件分析系统。

本包按交接文档 §4 的骨架组织：

    zhunxun/
      app.py            程序入口（后续）
      config.py         配置读写与校验
      resource.py       模型/规则/证据目录自检（后续）
      storage.py        SQLite 8 张表与 CRUD
      ai_core/          采样、检测、复核、判定、流水线（不依赖 PySide6）
      ui/               PySide6 界面（后续）
      resources/        config.json / rules.json / models/
      data/             运行期数据库、证据帧、日志、样例视频

当前里程碑：只打通「解码 → 采样 → 单帧推理 → ROI 判定 → 事件入库」。
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
