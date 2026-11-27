# Event priority

The optional backend scorer assigns a review priority to observed fence events. The number has no probabilistic interpretation or calibration against harm. Face observations, identity, clothing, nationality, presumed affiliation, vehicle class and OCR text have no scoring role.

## Current default policy

| Contribution | Points | Evidence required |
|---|---:|---|
| Restricted-zone entry | 35 | Same track observed outside and then inside the polygon, with sufficient continuity through debounce |
| Dwell | 25 | At least 10 seconds of continuous observed presence after that confirmation |
| Repeated entry | 20 | At least two confirmed entries for this track in the inclusive trailing 60 seconds |

Each active rule contributes once. A line crossing is recorded separately and contributes zero. The engine clamps the sum to 0–100. LOW starts at 0, MEDIUM at 25, HIGH at 60 and CRITICAL at 85. With today's default weights the largest possible sum is **80**, so CRITICAL is unreachable. The threshold remains configurable. The worker loads effective weights and levels from the validated policy, and sends them with assessments. The browser can display a custom policy.

For example, under uninterrupted observation, the initial confirmation gives 35. Ten seconds later the score reaches 60. A second confirmed entry within the repeat window starts at 55 and can reach 80 with dwell. Remaining inside generates no further entry points. The repeat bonus falls away once the earlier entry ages out.

## Quality and lifecycle

- An initial observation already inside can produce a debounced presence record. The entry is uncertain and the associated score is unavailable. A new or reacquired ID never inherits an earlier track's entries.
- The dashboard path carries edge-clipped boxes, elapsed interval, current and previous detector confidence, missing adjacent observations, class changes and skipped decoded frames where known. Reason flags persist through an interrupted entry and debounce. A clean frame inside cannot retroactively confirm the entry. An observed outside position allows a new entry evaluation.
- On observed exit the backend returns `max(0, ceil(exit_score - elapsed_seconds * decay_per_second))` on subsequent observations. With the default decay of 10 points/s, exit from 35 gives 35 immediately, 25 one second later and 15 two seconds later. The record retains the contributions at exit and the signed adjustment.
- On loss the track leaves the current dashboard immediately. No exit is inferred. After more than five seconds absent the engine removes its state on the next observation cycle. A previously positive last score emits a closure with unavailable priority. Observation gaps over one second clear dwell and repeat history by default. Reconnect, changed resolution and active fence changes reset state. Reappearing inside requires new evidence.
- The engine alerts only for active confirmed scores at MEDIUM or above. An upward level transition can alert immediately. Otherwise it can alert again once 10 seconds have elapsed since that track's last alert. An alert is a local record. While priority decays outside there are no new alerts.
- Events are emitted on changed reasons or level, alert, or qualifying expiry. Equal timestamps and optional duplicate event IDs are idempotent within a track. Live callers use observation timestamps. The engine bounds each history to 64 entry times and 128 event IDs and caps retained tracks at 512 by default.

## Reading the dashboard

Current tracks, recent events and history use backend assessments. Each numeric result includes the contributing rules and points, applicable range and thresholds, observation status and lifecycle policy. The video overlay distinguishes uncertain presence from confirmed entry. An unavailable or incomplete assessment has no numeric priority. A valid assessment with no qualifying event can show zero. UTC record creation time and source observation time use different clocks. Recorded sources use media seconds and live sources use time since the local monotonic clock's origin.

The JSON records contain `track_id`, `observed_at`, `confirmation`, `score`, `level`, `reasons`, rule `evidence`, effective `policy` and `alert`. Emitted assessments also carry a run-local event ID. Entry evidence references confirmation time, repeat evidence includes the contributing confirmation times, and exit evidence preserves the entry/dwell/repeat breakdown. Fence and track IDs are scoped to the session. The engine consumes track observations directly.

## Reviewing a fence event

Select a crossing, intrusion, track-loss record or risk assessment in Recent events or Activity. The timeline takes a snapshot of the retained events when opened. Each column uses one recorded observation time. The highlighted marker identifies the selected record. The dashboard retains the newest 80 events across all event types and labels history as truncated once an older event is evicted.

The **Observed evidence** row shows the recorded transition direction, debounced presence, reference point and quality fields where available. A zone entry supplies one transition time. Its previous outside observation has no separate timestamp in that record. Trajectory points have no individual observation times or membership labels. A loss marker uses the time the system recorded absence from a processed frame. The exact disappearance time is unknown. Skipped frames and observation gaps appear only when explicitly recorded.

The **Event priority** row shows emitted assessments with their backend reasons, points, confirmation times and alert flags. A cell without an assessment says so. Priority between recorded assessments is unknown, including during exit decay. An uncertain candidate retains its decision when a later event on the track earns a score. A loss observation and a risk-state expiry can occupy different columns.

Review is scoped to one session, track, applied fence revision, fence ID, tracking epoch and source clock. Live monotonic and video media seconds have separate origins. UTC record creation is shown separately when present. Missing scope or source time limits review to the selected record. Missing effective policy or explanatory evidence makes numeric priority unavailable. Opening the timeline reads the dashboard event history and has no effect on the detector, confirmation, scoring or alert decisions.

## Before the November 25 change

The former engine accepted debounced membership as entry, including a track first seen inside. It used the same entry, dwell, repeat, clamp, level, decay, cooldown and expiry defaults. It also added 10 for the vehicle flag or a listed vehicle class, and 10 for at least 40 pixels of accumulated box-bottom movement over at least five seconds inside. The listed classes were car, sedan, truck, bus, motorcycle, vehicle, SUV, van and pickup. This made object category and image jitter capable of changing the result. The new policy removes both bonuses and requires evidence of entry. Legacy configuration keys for those rules are accepted for compatibility and cannot enable them. Historical numeric records lacking the policy or evidence needed to explain the score display as unavailable.

The detection audit includes the replay measurements, evidence limits and verification commands. [Detection and fence audit](DETECTION_AUDIT.md)
