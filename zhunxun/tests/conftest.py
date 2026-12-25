import os
import sys
from pathlib import Path

import pytest

# 在无显示器环境也能运行导入界面的回归测试，不改变用户手动指定的 Qt 后端。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_PATH = PROJECT_ROOT / "zhunxun" / "resources" / "models" / "yolov8n.onnx"
RULES_DEMO = PROJECT_ROOT / "zhunxun" / "resources" / "rules.demo.json"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_frame():
    import cv2
    import numpy as np

    path = DATA_DIR / "frame_0300.jpg"
    if not path.is_file():
        pytest.skip(f"测试帧不存在: {path}")
    # Windows 下 cv2.imread 对中文路径会静默返回 None，用 imdecode 绕开。
    buffer = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        pytest.skip(f"测试帧无法读取: {path}")
    return frame


@pytest.fixture(scope="session")
def model_path() -> Path:
    if not MODEL_PATH.is_file():
        pytest.skip(f"模型不存在: {MODEL_PATH}")
    return MODEL_PATH
