"""Deterministic, bounded per-track risk lifecycle with no biometric inputs."""
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path


@dataclass
class RiskRules:
    weights: dict = field(default_factory=lambda: dict(entry=35, prolonged=25, repeated=20, vehicle=10, movement=10))
    levels: dict = field(default_factory=lambda: dict(LOW=0, MEDIUM=25, HIGH=60, CRITICAL=85))
    dwell_seconds: float = 10.0
    repeat_window_seconds: float = 60.0
    repeat_count: int = 2
    movement_pixels: float = 40.0
    movement_seconds: float = 5.0
    cooldown_seconds: float = 10.0
    decay_per_second: float = 10.0
    track_ttl_seconds: float = 5.0
    max_observation_gap: float = 1.0
    max_tracks: int = 512

    def __post_init__(self):
        if set(self.weights) != {"entry", "prolonged", "repeated", "vehicle", "movement"}:
            raise ValueError("Unknown or missing risk scoring rule")
        if set(self.levels) != {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
            raise ValueError("Risk levels must be LOW/MEDIUM/HIGH/CRITICAL")
        for value in [*self.weights.values(), *self.levels.values()]:
            if type(value) is not int or not 0 <= value <= 100:
                raise ValueError("Risk scores and thresholds must be integer values from 0 to 100")
        thresholds = [self.levels[key] for key in ("LOW", "MEDIUM", "HIGH", "CRITICAL")]
        if thresholds[0] != 0 or not all(a < b for a, b in zip(thresholds, thresholds[1:])):
            raise ValueError("Risk thresholds must increase strictly from LOW=0")
        for name in ("dwell_seconds", "repeat_window_seconds", "movement_pixels", "movement_seconds",
                     "cooldown_seconds", "decay_per_second", "track_ttl_seconds", "max_observation_gap"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Risk duration, movement and decay settings must be finite and positive")
        if type(self.repeat_count) is not int or not 2 <= self.repeat_count <= 64:
            raise ValueError("repeat_count must be 2..64")
        if type(self.max_tracks) is not int or not 1 <= self.max_tracks <= 4096:
            raise ValueError("max_tracks must be 1..4096")

    @classmethod
    def load(cls, path=None):
        if path is None:
            return cls()
        text = Path(path).read_text(encoding="utf-8")
        if str(path).lower().endswith((".yaml", ".yml")):
            import yaml
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Risk rules must be an object")
        return cls(**data)


@dataclass
class Assessment:
    track_id: int
    object_class: str
    observed_at: float
    score: int = 0
    level: str = "LOW"
    reasons: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    alert: bool = False
    emit: bool = False
    event_id: str | None = None
    event_type: str = "RISK_ASSESSMENT"

    def to_dict(self):
        data = asdict(self)
        data.pop("emit")
        data["score_type"] = "rule_score_not_probability"
        return data


@dataclass
class TrackRisk:
    last_seen: float
    inside: bool = False
    since: float | None = None
    entries: deque = field(default_factory=lambda: deque(maxlen=64))
    seen_events: deque = field(default_factory=lambda: deque(maxlen=128))
    position: tuple | None = None
    distance: float = 0.0
    last_alert: float = -float("inf")
    exit_at: float | None = None
    exit_score: int = 0
    assessment: Assessment | None = None


class RiskEngine:
    def __init__(self, rules: RiskRules | None = None, enabled=True):
        self.rules, self.enabled = rules or RiskRules(), enabled
        self.tracks: dict[int, TrackRisk] = {}
        self.sequence = self.events = self.alerts = 0
        self.max_score = 0

    def _level(self, score):
        return next(key for key in ("CRITICAL", "HIGH", "MEDIUM", "LOW") if score >= self.rules.levels[key])

    def _emit(self, result):
        self.sequence += 1
        result.emit, result.event_id = True, f"risk-{self.sequence:08d}"
        self.events += 1
        self.alerts += int(result.alert)

    def observe(self, track_id: int, object_class: str, now: float, *, restricted=False,
                confirmed=False, position=None, event_id=None, identity=None, vehicle=False) -> Assessment:
        # identity is accepted for callers that have optional face observations,
        # but deliberately never read, scored or stored.
        if type(track_id) is not int or not math.isfinite(now):
            raise ValueError("Risk observations need an integer track ID and finite timestamp")
        if position is not None and (len(position) != 2 or not all(math.isfinite(v) for v in position)):
            raise ValueError("Position must contain two finite coordinates")
        result = Assessment(track_id, object_class, now)
        if not self.enabled:
            return result
        state = self.tracks.get(track_id)
        if state is not None and (now < state.last_seen):
            raise ValueError("Risk timestamps must not move backwards within a track")
        if state is not None and state.assessment is not None and (
                now == state.last_seen or (event_id is not None and event_id in state.seen_events)):
            old = state.assessment
            return Assessment(track_id, object_class, now, old.score, old.level, old.reasons, old.evidence)
        if state is None:
            if len(self.tracks) >= self.rules.max_tracks:
                raise ValueError("Risk active-track bound exceeded; expire stale tracks first")
            state = self.tracks[track_id] = TrackRisk(now)
        gap = now-state.last_seen
        if gap > self.rules.max_observation_gap:
            state.inside, state.since, state.distance, state.position = False, None, 0.0, None
            state.entries.clear()  # Do not invent repeated entries across unobserved intervals.
        state.last_seen = now
        if event_id is not None:
            state.seen_events.append(event_id)
        while state.entries and now-state.entries[0] > self.rules.repeat_window_seconds:
            state.entries.popleft()
        active = bool(restricted and confirmed)
        previous = state.assessment
        if active:
            if not state.inside:
                state.entries.append(now)
                state.since, state.distance, state.position = now, 0.0, None
            state.exit_at = None
            if position is not None and state.position is not None:
                state.distance += math.dist(position, state.position)
            state.position = position
            dwell = now-state.since
            contributions = [("entry", "Confirmed restricted-zone entry", {"entries_in_window": len(state.entries)})]
            if dwell >= self.rules.dwell_seconds:
                contributions.append(("prolonged", "Continued observed presence inside restricted zone", {"dwell_seconds": round(dwell, 3)}))
            if len(state.entries) >= self.rules.repeat_count:
                contributions.append(("repeated", "Repeated restricted-zone entry", {"entry_count": len(state.entries), "window_seconds": self.rules.repeat_window_seconds}))
            if vehicle or object_class.lower() in ("car", "sedan", "truck", "bus", "motorcycle", "vehicle", "suv", "van", "pickup"):
                contributions.append(("vehicle", "Vehicle inside restricted zone", {}))
            if dwell >= self.rules.movement_seconds and state.distance >= self.rules.movement_pixels:
                contributions.append(("movement", "Persistently observed movement inside restricted zone", {"observed_path_pixels": round(state.distance, 2)}))
            for rule, reason, evidence in contributions:
                weight = self.rules.weights[rule]
                if weight:
                    result.score += weight
                    result.reasons.append(reason)
                    result.evidence.append(dict(rule=rule, points=weight, **evidence))
            result.score = min(100, result.score)
        else:
            if state.inside:
                state.exit_at, state.exit_score = now, previous.score if previous else 0
            if state.exit_at is not None:
                result.score = max(0, math.ceil(state.exit_score - (now-state.exit_at)*self.rules.decay_per_second))
                if result.score:
                    result.reasons = ["Recent restricted-zone event; score decaying after observed exit"]
                    result.evidence = [dict(rule="decay", exit_score=state.exit_score,
                        seconds_since_exit=round(now-state.exit_at, 3), points_per_second=self.rules.decay_per_second)]
            state.since, state.position = None, None
        state.inside = active
        result.level = self._level(result.score)
        previous_level = self.rules.levels[previous.level] if previous else 0
        escalation = self.rules.levels[result.level] > previous_level
        result.alert = active and result.score >= self.rules.levels["MEDIUM"] and (
            escalation or now-state.last_alert >= self.rules.cooldown_seconds)
        if result.alert:
            state.last_alert = now
        changed = (previous is None and result.score > 0) or (previous is not None and (
            result.level != previous.level or result.reasons != previous.reasons))
        if changed or result.alert:
            self._emit(result)
        self.max_score = max(self.max_score, result.score)
        state.assessment = result
        return result

    def expire(self, now: float, visible=()) -> list[Assessment]:
        expired = []
        active = set(visible)
        for tid, state in list(self.tracks.items()):
            if tid not in active and now-state.last_seen > self.rules.track_ttl_seconds:
                result = Assessment(tid, state.assessment.object_class if state.assessment else "object", now,
                    reasons=["Track lost; observation continuity unavailable"], event_type="RISK_TRACK_EXPIRED")
                if state.assessment and state.assessment.score:
                    self._emit(result)
                    expired.append(result)
                self.tracks.pop(tid)
        return expired

    def reset(self):
        self.tracks.clear()

    def summary(self):
        return dict(enabled=self.enabled, events=self.events, alerts=self.alerts, max_score=self.max_score,
                    active_tracks=len(self.tracks), rules=asdict(self.rules))
