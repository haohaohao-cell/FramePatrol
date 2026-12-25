"""把帧巡打包成 Windows 程序（PyInstaller onedir），无需目标电脑安装 Python。

用法（在项目根目录，使用已装好 requirements.txt 的 Python 环境）::

    .venv\\Scripts\\python packaging\\build_windows.py            # 打包 + 冒烟测试 + 压缩
    .venv\\Scripts\\python packaging\\build_windows.py --no-zip   # 只打包和测试，不压缩

产物：

* ``dist/FramePatrol/FramePatrol.exe``      图形界面（双击运行）
* ``dist/FramePatrol/FramePatrol-cli.exe``  命令行分析（批量处理、无界面环境测试用）
* ``dist/FramePatrol-Windows-x64.zip``       上面整个文件夹的压缩包，拷到别的电脑解压即用

两个 exe 共用同一个 ``_internal`` 运行库目录，模型、规则、配置和样例视频都打包在里面；
运行时数据（数据库、证据图、日志、导出文件）写在 exe 旁边的 ``data`` 目录。
打包完成后会用打包版命令行程序分析一遍样例视频，确认模型能加载、事件能产出，
失败则返回非 0 退出码。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DIST = PROJECT / "dist"
BUILD = PROJECT / "build" / "pyinstaller"
APP_NAME = "FramePatrol"
OUT_DIR = DIST / APP_NAME
ARCHIVE = DIST / f"{APP_NAME}-Windows-x64.zip"

# 只打包运行需要的资源；用户数据（data/*.db、证据、日志、导出）一律不进安装包。
DATA_FILES = [
    ("zhunxun/resources", "zhunxun/resources"),
    ("zhunxun/data/samples", "zhunxun/data/samples"),
]
# 用不到的大模块，排除后安装包能小几百 MB。
EXCLUDES = [
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtQuick3D", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
    "tkinter", "pytest", "pytestqt", "IPython",
]


def _log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def _check_environment() -> None:
    """确认当前 Python 已装好打包和运行所需的库，缺了就给出安装命令。"""
    missing = []
    for module in ("PyInstaller", "PySide6", "cv2", "onnxruntime", "numpy", "matplotlib"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        raise SystemExit(f"缺少依赖：{', '.join(missing)}\n"
                         f"请先执行：{sys.executable} -m pip install -r requirements.txt")
    model = PROJECT / "zhunxun" / "resources" / "models" / "yolov8n.onnx"
    if not model.is_file():
        raise SystemExit(f"模型文件不存在：{model}\n请按 zhunxun/resources/models/README.md 下载。")


def _write_entries(workdir: Path) -> tuple[Path, Path]:
    """生成图形界面和命令行两个入口脚本。"""
    gui = workdir / "framepatrol_gui.py"
    gui.write_text("from zhunxun.app import run_gui\n\n"
                   "if __name__ == '__main__':\n    raise SystemExit(run_gui())\n", encoding="utf-8")
    cli = workdir / "framepatrol_cli.py"
    cli.write_text("from zhunxun.run_minimal import main\n\n"
                   "if __name__ == '__main__':\n    raise SystemExit(main())\n", encoding="utf-8")
    return gui, cli


def _analysis_args(script: Path, name: str, *, windowed: bool) -> list[str]:
    args = [str(script), "--name", name, "--noconfirm", "--clean", "--onedir",
            "--paths", str(PROJECT), "--collect-submodules", "zhunxun",
            "--workpath", str(script.parent / name), "--specpath", str(script.parent),
            "--distpath", str(script.parent / "dist")]
    args.append("--windowed" if windowed else "--console")
    for src, dst in DATA_FILES:
        args += ["--add-data", f"{PROJECT / src}{';'}{dst}"]
    for mod in EXCLUDES:
        args += ["--exclude-module", mod]
    return args


def _run_pyinstaller(args: list[str]) -> None:
    cmd = [sys.executable, "-m", "PyInstaller", *args, "--log-level", "WARN"]
    _log("PyInstaller " + " ".join(args[:3]) + " …")
    result = subprocess.run(cmd, cwd=PROJECT)
    if result.returncode != 0:
        raise SystemExit(f"PyInstaller 失败，退出码 {result.returncode}")


def build() -> Path:
    """打包 GUI 与 CLI 两个 exe，合并到 dist/FramePatrol，返回该目录。"""
    _check_environment()
    # 旧程序目录内可能有真实运行数据；重复构建使用新目录，绝不清空旧版本。
    BUILD.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="pyinstaller_", dir=BUILD.parent))
    destination = DIST
    if OUT_DIR.exists() or ARCHIVE.exists():
        destination = Path(tempfile.mkdtemp(prefix="release_", dir=DIST))
    output = destination / APP_NAME
    gui, cli = _write_entries(workdir)
    started = time.perf_counter()
    _run_pyinstaller(_analysis_args(gui, APP_NAME, windowed=True))
    _run_pyinstaller(_analysis_args(cli, f"{APP_NAME}-cli", windowed=False))

    shutil.copytree(workdir / "dist" / APP_NAME, output)
    # 两个程序依赖相同，CLI 只需要它自己的 exe，运行库与 GUI 共用。
    shutil.copy2(workdir / "dist" / f"{APP_NAME}-cli" / f"{APP_NAME}-cli.exe", output)
    shutil.copy2(PROJECT / "docs" / "打包说明.md", output / "使用说明.md")
    _log(f"打包完成，用时 {time.perf_counter() - started:.0f} 秒：{output}")
    return output


def smoke_test(app_dir: Path) -> dict:
    """用打包版命令行程序分析样例视频，确认打包结果真的能跑。"""
    exe = app_dir / f"{APP_NAME}-cli.exe"
    sample = app_dir / "_internal" / "zhunxun" / "data" / "samples" / "vtest.avi"
    rules = app_dir / "_internal" / "zhunxun" / "resources" / "rules.demo.json"
    with tempfile.TemporaryDirectory(prefix="fp_smoke_") as tmp:
        out_json = Path(tmp) / "run.json"
        cmd = [str(exe), "--video", str(sample), "--rules", str(rules), "--db", str(Path(tmp) / "z.db"),
               "--data-dir", tmp, "--max-gap", "1.0", "--max-seconds", "40", "--quiet",
               "--json-out", str(out_json)]
        _log("冒烟测试：打包版分析样例视频前 40 秒 …")
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0 or not out_json.exists():
            # Windows 冻结程序向管道写入时可能使用系统编码。
            output = result.stdout + b"\n" + result.stderr
            try:
                detail = output.decode("utf-8")
            except UnicodeDecodeError:
                detail = output.decode("gb18030", errors="replace")
            raise SystemExit(f"冒烟测试失败（退出码 {result.returncode}）：\n{detail}")
        summary = json.loads(out_json.read_text(encoding="utf-8"))
    stats = summary.get("stats", summary)
    events = stats.get("events_total", len(summary.get("events", [])))
    if not events:
        raise SystemExit("冒烟测试失败：样例视频没有产出事件")
    _log(f"冒烟测试通过：事件 {events} 条")
    return stats


def make_zip(app_dir: Path) -> Path:
    """把程序文件夹压缩成 zip（不含任何用户数据）。"""
    archive = app_dir.parent / ARCHIVE.name
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(app_dir.rglob("*")):
            if path.is_file() and "data" not in path.relative_to(app_dir).parts[:1]:
                zf.write(path, Path(APP_NAME) / path.relative_to(app_dir))
    _log(f"压缩包：{archive}（{archive.stat().st_size / 1024 / 1024:.1f} MiB）")
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description="打包帧巡 Windows 程序")
    parser.add_argument("--no-zip", action="store_true", help="不生成 zip 压缩包")
    parser.add_argument("--skip-test", action="store_true", help="跳过打包后的冒烟测试")
    args = parser.parse_args()
    app_dir = build()
    if not args.skip_test:
        smoke_test(app_dir)
    size = sum(p.stat().st_size for p in app_dir.rglob("*") if p.is_file()) / 1024 / 1024
    _log(f"程序文件夹大小：{size:.0f} MB")
    if not args.no_zip:
        make_zip(app_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
