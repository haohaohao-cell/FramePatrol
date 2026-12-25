"""评测脚本的匹配与指标计算（不跑模型）。"""

from __future__ import annotations

from zhunxun.evaluate import Interval, evaluate, match_events, read_intervals, write_predictions


def iv(start, end, video="a.mp4", kind="passage_blocked", label=""):
    return Interval(video, kind, start, end, label)


def test_overlap_matching_is_one_to_one():
    """两个预测重叠同一个真实事件时，只有重叠更多的那个算命中，另一个算误报。"""
    truths = [iv(10, 40)]
    preds = [iv(18, 25), iv(20, 45)]
    matches, missed, fas = match_events(truths, preds)
    assert [(t.start, p.start) for t, p in matches] == [(10, 20)]
    assert missed == []
    assert [p.start for p, _ in fas] == [18]


def test_type_and_video_must_match():
    truths = [iv(10, 40), iv(10, 40, video="b.mp4")]
    preds = [iv(12, 30, kind="loitering"), iv(12, 30, video="b.mp4")]
    matches, missed, fas = match_events(truths, preds)
    assert len(matches) == 1 and matches[0][0].video == "b.mp4"
    assert len(missed) == 1 and len(fas) == 1


def test_near_miss_false_alarm_is_tagged():
    truths = [iv(10, 40)]
    preds = [iv(18, 40), iv(100, 108)]
    near = [iv(98, 105)]
    _, _, fas = match_events(truths, preds, near)
    assert len(fas) == 1 and fas[0][1] == near[0]


def test_summary_metrics():
    truths = [iv(0, 20), iv(50, 70), iv(100, 130), iv(0, 30, video="b.mp4")]
    preds = [iv(8, 20), iv(58, 70), iv(200, 210), iv(8, 30, video="b.mp4")]
    summary, per_video = evaluate(truths, preds, {"a.mp4": 1800, "b.mp4": 1800})
    assert summary["tp"] == 3 and summary["fn"] == 1 and summary["fp"] == 1
    assert summary["recall"] == 0.75 and summary["precision"] == 0.75
    assert summary["false_alarms_per_hour"] == 1.0
    assert summary["median_start_offset_s"] == 8.0
    assert summary["median_alarm_after_s"] == 16.0
    assert [v.video for v in per_video] == ["a.mp4", "b.mp4"]


def test_empty_predictions():
    summary, _ = evaluate([iv(0, 20)], [], {"a.mp4": 60})
    assert summary["recall"] == 0 and summary["precision"] == 0 and summary["f1"] == 0


def test_csv_roundtrip(tmp_path):
    preds = [iv(1.0, 9.5, label="person"), iv(2.0, 12.0, video="b.mp4", label="chair")]
    path = tmp_path / "p.csv"
    write_predictions(path, preds)
    assert read_intervals(path) == preds
    assert read_intervals(tmp_path / "missing.csv") == []

    # 在不含视频的交付目录中，仅用历史时长复算；故意把旧汇总设错，防止直接照抄。
    import json
    from zhunxun.evaluate import main

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("video,rules\na.mp4,a.json\nb.mp4,b.json\n", encoding="utf-8")
    meta = tmp_path / "summary.json"
    original = json.dumps({"summary": {"tp": 99}, "videos": [
        {"video": "a.mp4", "duration_s": 60}, {"video": "b.mp4", "duration_s": 120}]})
    meta.write_text(original, encoding="utf-8")
    args = ["--manifest", str(manifest), "--labels", str(path), "--events-csv", str(path),
            "--near-miss", str(tmp_path / "optional.csv"), "--videos-dir", str(tmp_path),
            "--out-dir", str(tmp_path)]
    assert main(args) == 0
    result = json.loads((tmp_path / "replay" / "summary.json").read_text(encoding="utf-8"))
    assert result["summary"]["tp"] == 2 and result["summary"]["total_minutes"] == 3.0
    assert (tmp_path / "replay" / "metrics.csv").is_file()
    assert meta.read_text(encoding="utf-8") == original
    assert main(args + ["--events-csv", str(tmp_path / "missing.csv")]) == 2


def test_metrics_csv_weighted_totals_and_replay(tmp_path):
    """汇总按事件数计算；有实测时间才给出吞吐，复算模式不能伪造吞吐。"""
    import csv
    from zhunxun.evaluate import write_metrics

    truth = [iv(0, 12), iv(25, 39), iv(0, 12, video="b.mp4")]
    preds = [iv(2, 10), iv(0, 12, video="b.mp4"), iv(18, 30, video="b.mp4")]
    _, videos = evaluate(truth, preds, {"a.mp4": 60, "b.mp4": 40})
    target = tmp_path / "metrics.csv"
    write_metrics(target, videos)
    with target.open(encoding="utf-8-sig", newline="") as fh:
        total = list(csv.DictReader(fh))[-1]
    assert total["video"] == "TOTAL" and total["throughput_x"] == ""
    assert float(total["precision"]) == float(total["recall"]) == float(total["f1"]) == 0.6667
    assert float(total["false_alarm_share"]) == 0.3333
    assert float(total["mean_estimated_alarm_offset_s"]) == 9.0
    videos[0].elapsed_s, videos[1].elapsed_s = 15, 10
    write_metrics(target, videos)
    with target.open(encoding="utf-8-sig", newline="") as fh:
        assert float(list(csv.DictReader(fh))[-1]["throughput_x"]) == 4.0


def test_strict_excludes_exact_half_and_touching():
    """刚好一半不满足“超过一半”；不将区间端点相接当作重叠。"""
    truth = [iv(0, 20)]
    for pred in (iv(0, 10), iv(20, 35), iv(19, 32), iv(1, 1)):
        assert not match_events(truth, [pred], mode="strict")[0]
    assert match_events(truth, [iv(0, 10.01)], mode="strict")[0]
    assert match_events(truth, [iv(19, 32)], mode="overlap")[0]
    assert not match_events(truth, [iv(20, 35)], mode="overlap")[0]
    assert not match_events([iv(0.1, 0.7)], [iv(0.1, 0.4)], mode="strict")[0]


def test_strict_rematches_instead_of_filtering_greedy_pairs():
    """第一条标注可选两个预测、第二条只能选一个；须重配而非仅过滤旧命中。"""
    t = [iv(4, 24), iv(9, 29)]
    p = [iv(4, 24), iv(0, 20)]
    for order in (p, list(reversed(p))):
        matches, missed, false = match_events(t, order, mode="strict")
        assert [(a.start, b.start) for a, b in matches] == [(4, 0), (9, 4)]
        assert not missed and not false


def test_two_modes_do_not_reuse_or_mutate_inputs():
    """同组多报、错片、不同事件类型分别处理，宽严计分独立。"""
    t, p = [iv(0, 10)], [iv(9, 19), iv(1, 10, kind="loitering"), iv(0, 10, video="b.mp4")]
    for mode, hits in [("strict", 0), ("overlap", 1), ("strict", 0)]:
        a, b, f = match_events(t, p, mode=mode)
        assert (len(a), len(b), len(f)) == (hits, 1 - hits, 3 - hits)
    assert len(t) == 1 and len(p) == 3


def test_frozen_dual_replay(tmp_path):
    """在无原视频环境复算固定样本，11 段的两个输出互不覆盖。"""
    import json
    from zhunxun.evaluate import main
    assert main(["--out-dir", str(tmp_path), "--videos-dir", str(tmp_path)]) == 0
    for folder, expected in [(tmp_path, (34, 11, 29)), (tmp_path / "overlap", (38, 7, 25))]:
        z = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        s = z["summary"]
        assert (s["tp"], s["fn"], s["fp"]) == expected
        assert (s["videos"], s["truth_events"], s["predicted_events"]) == (11, 45, 63)
        assert all(row["elapsed_s"] is None for row in z["videos"])
        assert s["tp"] + s["fp"] == s["predicted_events"]
        assert s["tp"] + s["fn"] == s["truth_events"]


def test_reject_wrong_manifest_predictions(tmp_path, capsys):
    """不能把旧两段预测配在十一段清单上并静默计成其余九段全漏。"""
    from zhunxun.evaluate import main
    path = tmp_path / "other.csv"
    write_predictions(path, [iv(0, 12, video="not_on_manifest.mp4")])
    assert main(["--events-csv", str(path), "--out-dir", str(tmp_path / "out")]) == 2
    assert "清单" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_replay_rejects_incomplete_duration_manifest(tmp_path):
    """即使预测没有多余片名，也不能用局部批次的摘要冒充全量复算。"""
    import json
    from zhunxun.evaluate import main

    path = tmp_path / "predictions.csv"
    write_predictions(path, [])
    meta = tmp_path / "summary.json"
    meta.write_text(json.dumps({"videos": [{"video": "IMG_0193.MOV", "duration_s": 214}]}),
                    encoding="utf-8")
    assert main(["--events-csv", str(path), "--out-dir", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()
