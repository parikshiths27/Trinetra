import json
import pytest
from trinetra.risk.engine import RiskEngine, RiskRules


def observe(engine, now, **kwargs):
    return engine.observe(12, "person", now, restricted=True, confirmed=True, **kwargs)


def test_no_event_and_unknown_identity_never_increase_risk():
    engine = RiskEngine()
    result = engine.observe(12, "person", 0, identity="Unknown")
    assert result.score == 0 and result.level == "LOW" and not result.alert and not result.emit
    assert engine.observe(13, "person", 0, restricted=True, confirmed=False).score == 0


def test_single_intrusion_explains_every_point():
    result = observe(RiskEngine(), 0)
    assert result.score == 35 and result.level == "MEDIUM" and result.alert and result.emit
    assert sum(e["points"] for e in result.evidence) == result.score
    assert "probability" in result.to_dict()["score_type"]


def test_prolonged_intrusion_and_escalation_bypasses_cooldown():
    engine = RiskEngine(RiskRules(dwell_seconds=2, cooldown_seconds=100))
    assert observe(engine, 0).score == 35
    assert not observe(engine, 1).emit
    result = observe(engine, 2)
    assert result.score == 60 and result.level == "HIGH" and result.alert
    assert any(e["rule"] == "prolonged" for e in result.evidence)


def test_repeated_intrusion_window_and_deduplication():
    engine = RiskEngine(RiskRules(repeat_window_seconds=4))
    observe(engine, 0, event_id="entry1")
    duplicate = observe(engine, .5, event_id="entry1")
    assert not duplicate.emit and len(engine.tracks[12].entries) == 1
    engine.observe(12, "person", 1)
    result = observe(engine, 2, event_id="entry2")
    assert result.score == 55 and any(e["rule"] == "repeated" for e in result.evidence)
    for stamp in (3, 4, 5):
        observe(engine, stamp)
    assert observe(engine, 6).score == 35


def test_multiple_simultaneous_rules_clamp_score_and_have_evidence():
    engine = RiskEngine(RiskRules(dwell_seconds=1, movement_seconds=1, movement_pixels=10,
                                  weights=dict(entry=75, prolonged=30, repeated=20, vehicle=20, movement=20)))
    engine.observe(1, "Sedan", 0, restricted=True, confirmed=True, position=(0, 0))
    result = engine.observe(1, "Sedan", 1, restricted=True, confirmed=True, position=(20, 0))
    assert result.score == 100 and result.level == "CRITICAL"
    assert {e["rule"] for e in result.evidence} == {"entry", "prolonged"}
    assert "vehicle" not in result.policy["weights"]


def test_cooldown_no_per_frame_duplicate_incidents():
    engine = RiskEngine(RiskRules(cooldown_seconds=2))
    assert observe(engine, 0).alert
    assert not observe(engine, .1).emit
    assert not observe(engine, .2).emit
    observe(engine, 1)
    assert observe(engine, 2).alert
    assert engine.alerts == 2


def test_exit_deescalates_deterministically_and_expires_lost_track():
    engine = RiskEngine()
    observe(engine, 0)
    assert engine.observe(12, "person", .5).score == 35
    assert engine.observe(12, "person", 1.5).score == 25
    result = engine.observe(12, "person", 2.5)
    assert result.score == 15 and result.level == "LOW" and not result.alert
    assert engine.expire(8)[0].event_type == "RISK_TRACK_EXPIRED"
    assert not engine.tracks


def test_missing_observations_do_not_count_as_prolonged_dwell():
    engine = RiskEngine(RiskRules(dwell_seconds=2))
    observe(engine, 0)
    assert observe(engine, 10).score == 35
    assert len(engine.tracks[12].entries) == 1


def test_track_lifecycle_reset_and_disabled_engine():
    engine = RiskEngine()
    observe(engine, 0)
    engine.reset()
    assert not engine.tracks
    disabled = RiskEngine(enabled=False)
    assert observe(disabled, 0).score == 0 and not disabled.tracks


def test_synthetic_timestamps_and_configurable_thresholds(tmp_path):
    path = tmp_path / "risk.json"
    path.write_text(json.dumps(dict(weights=dict(entry=10, prolonged=0, repeated=0, vehicle=0, movement=0),
                                   levels=dict(LOW=0, MEDIUM=5, HIGH=15, CRITICAL=20))))
    result = observe(RiskEngine(RiskRules.load(path)), 100000)
    assert result.score == 10 and result.level == "MEDIUM"


@pytest.mark.parametrize("changes", [dict(dwell_seconds=float("nan")), dict(cooldown_seconds=0),
    dict(levels=dict(LOW=0, MEDIUM=50, HIGH=25, CRITICAL=85)), dict(max_tracks=0), dict(weights={})])
def test_invalid_rules_rejected(changes):
    with pytest.raises(ValueError):
        RiskRules(**changes)


def test_backward_time_and_invalid_positions_rejected():
    engine = RiskEngine()
    observe(engine, 1)
    with pytest.raises(ValueError):
        observe(engine, 0)
    with pytest.raises(ValueError):
        observe(engine, 2, position=(float("nan"), 0))


def test_default_config_matches_code_defaults():
    assert RiskRules.load("configs/risk_rules.json") == RiskRules()


def test_decay_explains_origin_and_loss_withholds_score():
    engine = RiskEngine()
    entry = observe(engine, 0)
    engine.observe(12, "person", .5)
    decay = engine.observe(12, "person", 1.25)
    rule, = decay.evidence
    assert decay.score == 28 and decay.confirmation == "observed_exit"
    assert rule["exit_contributions"] == entry.evidence
    assert rule["exit_score"] + rule["points"] == decay.score
    loss, = engine.expire(7)
    assert loss.confirmation == "uncertain" and loss.score is loss.level is None


def test_quality_loss_cancels_repeat_history_without_fabricating_exit():
    engine = RiskEngine()
    observe(engine, 0)
    uncertain = observe(engine, .1, uncertainty=["box_at_frame_edge"])
    assert uncertain.score is None and not uncertain.alert
    assert not observe(engine, .2, uncertainty=["box_at_frame_edge"]).emit
    engine.observe(12, "person", .3)
    assert observe(engine, .4).score == 35
