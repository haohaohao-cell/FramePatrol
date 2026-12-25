import pytest

from zhunxun.ai_core.detector import Detection
from zhunxun.ai_core.rule_engine import (
    Rule,
    RuleEngine,
    RuleError,
    load_rules,
    point_in_polygon,
)

FRAME = (240, 320)  # h, w


def _det(x=160.0, y=180.0, score=0.8, class_id=0, w=20.0, h=50.0):
    return Detection(
        class_id=class_id,
        class_name="person",
        score=score,
        box=(x - w / 2, y - h, x + w / 2, y),
    )


def _rule(**overrides):
    payload = {
        "name": "测试",
        "event_type": "passage_blocked",
        "classes": [0],
        "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 1.0], [0.2, 1.0]],
        "dwell_s": 2.5,
        "conf_thr": 0.4,
        "cooldown_s": 10.0,
        "severity": "high",
    }
    payload.update(overrides)
    rule = Rule(
        id=1,
        name=payload["name"],
        event_type=payload["event_type"],
        classes=frozenset(payload["classes"]),
        polygon=tuple(tuple(p) for p in payload["polygon"]),
        dwell_s=payload["dwell_s"],
        conf_thr=payload["conf_thr"],
        cooldown_s=payload["cooldown_s"],
        severity=payload["severity"],
    )
    return rule


def test_point_in_polygon():
    square = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    assert point_in_polygon(0.5, 0.5, square)
    assert not point_in_polygon(0.1, 0.5, square)
    assert not point_in_polygon(0.5, 0.9, square)
    assert not point_in_polygon(0.5, 0.5, [[0.0, 0.0], [1.0, 1.0]])


def test_event_emitted_at_dwell_and_extended_on_flush():
    engine = RuleEngine([_rule()], max_gap_s=2.5)
    drafts = []
    for second in range(6):
        result = engine.update(second, [_det()], frame_no=second, frame_shape=FRAME)
        drafts.extend(result.drafts)
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.start_ts == pytest.approx(0.0)
    assert draft.end_ts == pytest.approx(3.0)
    assert draft.duration >= 2.5

    closed = engine.flush()
    assert len(closed.updates) == 1
    assert closed.updates[0].end_ts == pytest.approx(5.0)
    assert closed.updates[0].duration == pytest.approx(5.0)


def test_outside_roi_never_emits():
    engine = RuleEngine([_rule()])
    for second in range(10):
        result = engine.update(second, [_det(x=10, y=180)], frame_no=second, frame_shape=FRAME)
        assert not result.drafts
    assert not engine.flush().drafts


def test_class_and_confidence_filter():
    engine = RuleEngine([_rule(classes=[0], conf_thr=0.6)])
    result = engine.update(0, [_det(class_id=2), _det(score=0.3)], frame_no=0, frame_shape=FRAME)
    assert not result.drafts
    assert engine.stats.hits == 0


def test_gap_closes_run_and_cooldown_blocks_new_event():
    engine = RuleEngine([_rule(dwell_s=2.5, cooldown_s=10.0)], max_gap_s=2.5)
    for second in range(4):
        engine.update(second, [_det()], frame_no=second, frame_shape=FRAME)
    # 离开：6 秒时 gap > 2.5，旧片段结束，同时新命中被冷却拦住。
    result = engine.update(6.0, [_det()], frame_no=60, frame_shape=FRAME)
    assert not result.drafts
    assert engine.stats.cooldown_skips >= 1

    # 冷却期后重新进入，3 秒后再次出事件。
    drafts = []
    for second in (13.0, 14.0, 15.0, 16.0):
        drafts.extend(
            engine.update(second, [_det()], frame_no=int(second * 10), frame_shape=FRAME).drafts
        )
    assert len(drafts) == 1
    assert drafts[0].start_ts == pytest.approx(13.0)


@pytest.mark.parametrize('last_seen, reentry, second_start', [(20, 24, 38), (40, 44, 44)])
def test_region_cooldown_starts_at_trigger_not_close(last_seen, reentry, second_start):
    """0 秒入场，8 秒首次触发；普通区域规则从 38 秒起允许新片段。"""
    engine = RuleEngine([_rule(dwell_s=8, cooldown_s=30)], max_gap_s=2.5)
    starts, ends = [], []
    for t in range(second_start + 9):
        hits = [_det()] if t <= last_seen or t >= reentry else []
        result = engine.update(t, hits, frame_no=t, frame_shape=FRAME)
        starts.extend((d.start_ts, d.end_ts) for d in result.drafts)
        ends.extend(u.end_ts for u in result.updates)
    assert starts == [(0, 8), (second_start, second_start + 8)]
    assert ends == [last_seen]


def test_low_confidence_hit_does_not_start_event():
    engine = RuleEngine([_rule(conf_thr=0.7)])
    for second in range(5):
        engine.update(second, [_det(score=0.5)], frame_no=second, frame_shape=FRAME)
    assert not engine.flush().drafts
    assert engine.stats.hits == 0


def test_loitering_times_stationary_people_separately():
    engine = RuleEngine([_rule(event_type="loitering", dwell_s=3.0)])
    drafts = []
    for second in range(5):
        hits = [_det(x=95), _det(x=145 + second * 15)]
        if second < 4:
            hits.append(_det(x=235))
        result = engine.update(second, hits, frame_no=second, frame_shape=FRAME)
        drafts.extend(result.drafts)
    assert [draft.bbox for draft in drafts] == [_det(x=95).box, _det(x=235).box]
    assert len({draft.token for draft in drafts}) == 2


def test_unclassified_occupancy_can_gain_a_class_without_restarting():
    rule = _rule(classes=[28], dwell_s=2.0)
    engine = RuleEngine([rule])
    box = _det().box
    unknown = Detection(-1, "unknown_object", 0.0, box)
    suitcase = Detection(28, "suitcase", 0.8, box)
    for second in range(4):
        result = engine.update(second, [], frame_no=second, frame_shape=FRAME,
                               occupancy={rule.id: [unknown if second < 3 else suitcase]})
        if second == 2:
            assert result.drafts[0].object_name == "unknown_object"
    update, = engine.flush().updates
    assert update.object_name == "suitcase"
    assert update.duration == 3.0


def test_loitering_sixty_seconds_and_reentry():
    """使用正式 60 秒阈值：不足不报，达标报一次，离开后不累计上次时长。"""
    engine = RuleEngine([_rule(event_type="loitering", dwell_s=60.0)], max_gap_s=2.5)
    for second in range(60):
        result = engine.update(second, [_det()], frame_no=second, frame_shape=FRAME)
        assert not result.drafts
    trigger = engine.update(60, [_det()], frame_no=60, frame_shape=FRAME)
    assert len(trigger.drafts) == 1 and trigger.drafts[0].duration == 60
    for second in range(61, 67):
        assert not engine.update(second, [], frame_no=second, frame_shape=FRAME).drafts
    for second in range(67, 127):
        assert not engine.update(second, [_det()], frame_no=second, frame_shape=FRAME).drafts
    assert len(engine.update(127, [_det()], frame_no=127, frame_shape=FRAME).drafts) == 1


def test_load_rules_demo():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "resources" / "rules.demo.json"
    rules = load_rules(path)
    assert len(rules) == 1
    assert rules[0].enabled


def test_load_rules_rejects_bad_polygon(tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(
        '[{"name":"x","event_type":"e","classes":[0],"polygon":[[0,0],[1,1]],'
        '"dwell_s":1,"conf_thr":0.5,"cooldown_s":1,"severity":"high"}]',
        encoding="utf-8",
    )
    with pytest.raises(RuleError):
        load_rules(path)
