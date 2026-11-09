# Explainable rule scores

Risk is a deterministic priority score from **observed security events**, not a
probability, diagnosis of intent, or automatic enforcement decision. No identity,
unknown-face status, face expression, demographic attribute, clothing or OCR text
contributes. Recognition and ANPR can be disabled independently.

The engine consumes timestamped tracked-object observations, explicit restricted
zone membership and the existing intrusion debouncer's confirmation. Being
detected in a frame without a confirmed security event gives score 0 / LOW.

Default rules in `configs/risk_rules.json`:

| Rule | Points | Evidence |
| --- | ---: | --- |
| Confirmed restricted-zone entry | 35 | Track and entry count |
| Continued observed presence | 25 | >=10 seconds after confirmation |
| Repeated entry | 20 | >=2 confirmed entries within 60 seconds |
| Vehicle inside restricted zone | 10 | Observed vehicle class |
| Persistent movement inside zone | 10 | >=40 pixels of observed path over >=5 seconds |

Scores add and clamp at 100. LOW starts at 0, MEDIUM at 25, HIGH at 60,
CRITICAL at 85. Weights, thresholds and durations are configurable; JSON and YAML
are supported and validated. These are demonstration rules, not calibrated
security severity. Movement thresholds are image-space pixels and require camera
specific evaluation; detector jitter may contribute to path length.

Only confirmed inside observations accumulate dwell/movement. An observation gap
over one second resets continuity and repeat history; time with no observation
cannot establish prolonged intrusion. Initial observation already inside a zone
can become a confirmed intrusion after the usual debounce. Repeated entries are
local to a track lifecycle, not inferred across different tracking IDs.

After an observed exit, score decays at 10 points/second from its exit value.
Lost tracks emit a lifecycle closure after five seconds, then release memory;
this is a loss of observation, not proof that an object exited or an area is safe.
Reconnects, resolution changes and tracking resets clear rule state. Capture/fence
reliability failures appear in status reports rather than raising someone's risk.

Structured events are emitted on rule/level changes, lifecycle closure and alert
cooldown. Default alert cooldown is 10 seconds per track; a severity escalation
can alert immediately. Continuous video frames do not produce a new incident on
every update. Duplicate timestamp/event-ID observations cannot repeat an entry.
Per-track entry/event-ID histories and the number of retained tracks are bounded.

`Assessment.to_dict()` includes a run-local event ID, source observation time,
object class/track ID, score, level, reasons, contributing evidence and an `alert`
boolean. Delivery is separate: the engine computes decisions; callers write
JSONL and overlays. No email/SMS/external alert delivery is implemented.

Example API for synthetic/offline evaluation:

```python
from trinetra.risk.engine import RiskEngine, RiskRules
engine = RiskEngine(RiskRules.load('configs/risk_rules.json'))
result = engine.observe(12, 'person', 0.0, restricted=True, confirmed=True)
assert result.score == 35
print(result.to_dict())
```

Verification: **17 risk tests passed**, including prolonged/repeated events,
simultaneous rules, clamp, deduplication, cooldown, escalation/de-escalation,
missing observations, lost tracks, disabled mode and unknown identity neutrality.
Operating-hour rules and learned risk models are not implemented.
