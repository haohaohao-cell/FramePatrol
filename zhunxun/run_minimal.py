"""最小链路命令行：一条命令跑完 解码→采样→推理→ROI 判定→入库。

示例（仓库根目录 D:\\python课作业）：

    py -3.14 -m zhunxun.run_minimal ^
        --video zhunxun\\data\\samples\\vtest.avi ^
        --rules zhunxun\\resources\\rules.demo.json ^
        --max-seconds 30

输出：控制台摘要；指定 ``--json-out`` 时另写运行摘要 JSON；SQLite 事件/证据落盘。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .ai_core.detector import YoloV8Onnx
from .ai_core.pipeline import PipelineError, RunStats, VideoPipeline
from .ai_core.recheck import RecheckParams, Rechecker
from .ai_core.rule_engine import RuleError, load_rules
from .ai_core.sampler import SamplerParams
from .config import PACKAGE_ROOT, ConfigError, load_config, validate_config
from .config import data_dir as resolve_data_dir
from .config import model_path as resolve_model_path
from .logger import setup_logging
from .storage import Database, StorageError


def build_parser() -> argparse.ArgumentParser:
    """定义命令行参数（视频、规则、数据库路径、线程数、是否复核等）。"""
    parser = argparse.ArgumentParser(
        prog="python -m zhunxun.run_minimal",
        description="帧巡最小链路：解码 → 自适应采样 → YOLOv8n 推理 → ROI 判定 → 事件入库",
    )
    parser.add_argument("--video", required=True, help="输入视频路径（mp4/avi/mov）")
    parser.add_argument("--config", help="config.json 路径（默认 resources/config.json）")
    parser.add_argument("--rules", help="rules.json 路径（默认 resources/rules.json）")
    parser.add_argument("--db", help="SQLite 路径（默认 <data_dir>/zhunxun.db）")
    parser.add_argument("--data-dir", help="覆盖 config.app.data_dir")
    parser.add_argument("--model", help="覆盖 config.model.path")
    parser.add_argument("--threads", type=int, help="覆盖 onnxruntime intra_op 线程数")
    parser.add_argument("--conf", type=float, help="覆盖 detector 默认置信度阈值")
    parser.add_argument("--max-seconds", type=float, help="只处理视频前 N 秒（调试用）")
    parser.add_argument(
        "--max-gap", type=float, default=2.5,
        help="两次命中间隔超过该秒数视为离开（默认 2.5s；低帧率采样可调小）",
    )
    parser.add_argument("--no-evidence", action="store_true", help="不写证据帧")
    parser.add_argument("--no-recheck", action="store_true", help="关闭两阶段复核")
    parser.add_argument(
        "--tile-scan", action="store_true",
        help="把含行李箱的规则区域切块再检测，找小箱子（很慢；默认按 config.occupancy.tile_scan）",
    )
    parser.add_argument("--json-out", help="运行摘要 JSON 路径")
    parser.add_argument("--quiet", action="store_true", help="不打印进度条")
    return parser


def _user_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _config_path(value: str | None) -> Path:
    if value:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return path
    return PACKAGE_ROOT / "resources" / "config.json"


def _rules_path(value: str | None) -> Path:
    if value:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return path
    return PACKAGE_ROOT / "resources" / "rules.json"


def _print_summary(stats: RunStats, db: Database) -> None:
    print()
    print("=" * 72)
    print("帧巡 · 最小链路运行摘要")
    print("=" * 72)
    print(f"视频      : {stats.video_path}")
    print(f"分辨率    : {stats.width}x{stats.height} @ {stats.fps:.2f} fps，时长 {stats.duration_s:.1f}s")
    print(f"模型      : {stats.model}  [{', '.join(stats.providers)}]")
    print(f"帧        : 解码 {stats.frames_total} 帧，采样/推理 {stats.frames_sampled} 帧"
          f"（{stats.sampled_fps:.2f} fps，较固定 5 fps 降 "
          f"{stats.sampling_reduction * 100:.1f}%）")
    print(f"检测      : {stats.detections_total} 个目标，平均单帧推理 {stats.infer_ms_avg:.1f} ms")
    if stats.recheck_total:
        print(f"两阶段复核: {stats.recheck_total} 次，分数提升 {stats.recheck_raised} 次，"
              f"升为可信 {stats.recheck_improved} 次"
              f"（改判率 {stats.recheck_improved / stats.recheck_total * 100:.1f}%，"
              f"耗时 {stats.recheck_s:.2f}s）")
    print(f"事件      : {stats.events_total} 条，证据帧 {stats.evidence_total} 张")
    print(f"耗时      : 解码 {stats.decode_s:.2f}s | 采样 {stats.sample_s:.2f}s | "
          f"推理 {stats.infer_s:.2f}s | 判定 {stats.rule_s:.2f}s | 写库 {stats.db_s:.2f}s")
    print(f"总耗时    : {stats.total_s:.2f}s，处理速度 {stats.throughput_x:.2f}x 实时")
    print(f"数据库    : {db.path}")
    print("-" * 72)

    events = db.list_events(stats.video_id)
    if not events:
        print("没有事件。检查 ROI 多边形、规则类别、dwell_s 是否匹配这段视频。")
        return

    rules = {int(row["id"]): row["name"] for row in db.list_rules()}
    print(f"{'ID':>3}  {'起止(s)':<17} {'时长':>5}  {'等级':<6} {'置信':>5}  规则")
    for event in events:
        print(
            f"{event['id']:>3}  "
            f"{event['start_ts']:>6.2f}-{event['end_ts']:<8.2f} "
            f"{event['duration']:>5.1f}  "
            f"{event['severity']!s:<6} "
            f"{float(event['conf_avg'] or 0):>5.2f}  "
            f"{rules.get(int(event['rule_id']), '?')}"
        )
    print("-" * 72)
    first = events[0]
    evidence = db.list_evidence(int(first["id"]))
    if evidence:
        print(f"首条证据帧: {evidence[0]['thumb_path']}")


def _write_json(path: Path, stats: RunStats, db: Database) -> None:
    events = []
    for event in db.list_events(stats.video_id):
        evidence = db.list_evidence(int(event["id"]))
        events.append(
            {
                "id": event["id"],
                "rule_id": event["rule_id"],
                "start_ts": event["start_ts"],
                "end_ts": event["end_ts"],
                "duration": event["duration"],
                "severity": event["severity"],
                "conf_avg": event["conf_avg"],
                "status": event["status"],
                "evidence": [
                    {
                        "frame_no": item["frame_no"],
                        "ts": item["ts"],
                        "path": item["thumb_path"],
                        "bbox": json.loads(item["bbox"]) if item["bbox"] else None,
                        "conf": item["conf"],
                        "stage": item["stage"],
                    }
                    for item in evidence
                ],
            }
        )
    payload = {"stats": stats.as_dict(), "events": events}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"运行摘要 JSON: {path}")


def main(argv: Sequence[str] | None = None) -> int:
    """命令行分析一段视频并打印统计与事件列表，不需要图形界面，适合批量处理和调试。

    Returns:
        退出码：0 成功；2 配置、规则、视频或数据库出错；130 用户按 Ctrl+C 取消。
    """
    args = build_parser().parse_args(argv)

    try:
        config = load_config(_config_path(args.config))
    except ConfigError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2

    # 命令行覆盖配置
    if args.threads is not None:
        config["model"]["threads"] = args.threads
    if args.conf is not None:
        config["model"]["conf_thr"] = args.conf
    if args.model:
        config["model"]["path"] = str(_user_path(args.model))
    if args.data_dir:
        config["app"]["data_dir"] = str(_user_path(args.data_dir))
    errors = validate_config(config)
    if errors:
        print("配置错误: " + "；".join(errors), file=sys.stderr)
        return 2

    try:
        data_dir = resolve_data_dir(config)
        log = setup_logging(data_dir / "logs", config["app"]["log_level"])
        log.info("启动最小链路: video=%s", args.video)

        rules = load_rules(_rules_path(args.rules))
        detector = YoloV8Onnx(
            resolve_model_path(config),
            input_size=int(config["model"]["input_size"]),
            conf_thr=float(config["model"]["conf_thr"]),
            iou_thr=float(config["model"]["iou_thr"]),
            providers=config["model"]["providers"],
            threads=int(config["model"]["threads"]),
        )
        db_path = _user_path(args.db) or (data_dir / "zhunxun.db")
        db_path.parent.mkdir(parents=True, exist_ok=True)

        with Database(db_path) as db:
            def on_progress(progress: float, ts: float) -> None:
                if not args.quiet:
                    print(f"\r处理中 {progress * 100:5.1f}%  t={ts:7.1f}s", end="", flush=True)

            pipeline = VideoPipeline(
                db,
                detector,
                rules,
                data_dir=data_dir,
                sampler_params=SamplerParams(
                    fps_min=float(config["sampler"]["fps_min"]),
                    fps_max=float(config["sampler"]["fps_max"]),
                    diff_thr=float(config["sampler"]["diff_thr"]),
                    blur_thr=float(config["sampler"]["blur_thr"]),
                    info_floor=float(config["sampler"].get("info_floor", 0.10)),
                ),
                save_evidence=not args.no_evidence,
                max_gap_s=args.max_gap,
                progress_cb=on_progress,
                rechecker=None if args.no_recheck or not config["recheck"]["enable"] else
                Rechecker(detector, RecheckParams(
                    conf_low=float(config["recheck"]["conf_low"]),
                    conf_high=float(config["recheck"]["conf_high"]),
                    expand=float(config["recheck"]["expand"]))),
                tile_scan=args.tile_scan or bool(config["occupancy"]["tile_scan"]),
            )
            stats = pipeline.run(args.video, max_seconds=args.max_seconds)
            if not args.quiet:
                print()
            _print_summary(stats, db)
            if args.json_out:
                _write_json(_user_path(args.json_out), stats, db)
            return 0
    except (ConfigError, RuleError, FileNotFoundError, PipelineError, StorageError) as exc:
        print(f"运行失败: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
