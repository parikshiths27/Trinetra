"""Event review contract, exercised without a model, camera or media input."""
import html
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from trinetra.dashboard.session import Session, event_view
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.risk.engine import RiskEngine


def session_snapshot(events, session_id="run-one"):
    session = Session(dict(risk=True, seconds=30, monitoring_mode="polygon"))
    session.directory = Path(session_id)
    packets = [json.dumps({"event": event}).encode() + b"\n" for event in events]
    session.worker = SimpleNamespace(stdout=io.BytesIO(b"".join(packets)))
    session.read_worker(session.worker)
    return session.snapshot()


def record(kind, event_type, stamp, **fields):
    raw = dict(event_type=event_type, observed_at=stamp, time_base="video_seconds",
               fence_id="gate", track_id=7)
    raw.update(fields)
    return dict(event_view(kind, raw), epoch=0, fence_revision=1)


def chrome_executable():
    chrome = shutil.which("chromium") or shutil.which("google-chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if not Path(chrome).is_file():
        pytest.skip("Local Chromium required for timeline review")
    return chrome


def review_page(tmp_path, script):
    web = Path("trinetra/dashboard/web")
    page = (web / "index.html").read_text(encoding="utf-8")
    for asset in ("fences.js", "monitor.js", "monitor.css"):
        shutil.copyfile(web / asset, tmp_path / asset)
        page = page.replace('"/' + asset + '"', '"' + asset + '"')
    path = tmp_path / "timeline.html"
    path.write_text(page.replace("</body>", script + "</body>"), encoding="utf-8")
    return path


def browser_reviews(tmp_path, cases):
    """Click the dashboard's real buttons and read the rendered two-row tables."""
    script = """<script>
    window.fetch = () => new Promise(() => {});
    window.addEventListener("load", () => {
      const results = [];
      try {
        for (const [s, sequence, list] of CASES) {
          render(s);
          location.hash = list === "history-list" ? "#history" : "#monitor";
          navigate();
          const button = document.querySelector("#"+list+" button[data-sequence='"+sequence+"']");
          button.click();
          const dialog = $("timeline");
          if (!dialog.open) throw Error("Review button did not open the timeline");
          const cells = id => [...$(id).cells].slice(1).map(c => c.innerText);
          results.push({times:cells("timeline-times"), evidence:cells("timeline-evidence"),
            priority:cells("timeline-priority"), decision:$("timeline-decision").textContent,
            context:$("timeline-context").textContent, coverage:$("timeline-coverage").textContent,
            selected:dialog.querySelector(".selected-record").textContent});
          render({...s, session:"another-session", events:[]});
          if (dialog.open) throw Error("Selection survived a session change");
        }
      } catch (error) { results.push(String(error)); }
      const output = document.createElement("pre");
      output.id = "result"; output.textContent = JSON.stringify(results); document.body.append(output);
    });
    </script>""".replace("CASES", json.dumps(cases).replace("<", "\\u003c"))
    path = review_page(tmp_path, script)
    run = subprocess.run([chrome_executable(), "--headless=new", "--disable-gpu", "--disable-background-networking",
                          "--no-first-run", "--user-data-dir=" + str(tmp_path / "profile"),
                          "--dump-dom", path.as_uri()], capture_output=True, timeout=30)
    match = re.search(r'<pre id="result">(.*?)</pre>', run.stdout.decode("utf-8"), re.S)
    assert match, run.stderr.decode(errors="replace")[-1500:]
    results = json.loads(html.unescape(match[1]))
    assert len(results) == len(cases) and all(isinstance(row, dict) for row in results), results
    return results


def test_retention_marks_only_actual_eviction_and_rejects_old_worker():
    events = [record("crossing", "ZONE_ENTRY", n) for n in range(81)]
    assert not session_snapshot(events[:80])["historyTruncated"]
    snapshot = session_snapshot(events)
    assert snapshot["historyTruncated"]
    assert [e["sequence"] for e in snapshot["events"]] == list(range(81, 1, -1))
    session = Session(dict(risk=True, seconds=30, monitoring_mode="polygon"))
    stale = SimpleNamespace(stdout=io.BytesIO(json.dumps({"event": events[0]}).encode()))
    session.read_worker(stale)
    assert not session.snapshot()["events"]


def test_recorded_assessments_and_sparse_fence_evidence(tmp_path):
    engine = RiskEngine()
    records, emitted = [], []
    for stamp in range(26):
        active = stamp not in (11, 12)
        if stamp in (0, 13):
            records.append(record("crossing", "ZONE_ENTRY", stamp, confirmation="observed_transition"))
            records.append(record("intrusion", "INTRUSION", stamp, confirmation="debounce_confirmed",
                                  reference_point=[41, 27], frame_number=stamp + 1))
        elif stamp == 11:
            records.append(record("crossing", "ZONE_EXIT", stamp, confirmation="observed_transition"))
        result = engine.observe(7, "person", stamp, restricted=active, confirmed=active)
        if result.emit:
            emitted.append(result)
            event = result.to_dict()
            records.append(record("risk", event.pop("event_type"), stamp, **event))
            if stamp == 0:
                records.append(dict(records[-1]))  # Re-delivered risk event.
    records.append(record("status", "TRACK_OBSERVATION_LOST", 26, confirmation="uncertain",
                          reason="absent_from_processed_frame"))
    expired, = engine.expire(31)
    event = expired.to_dict()
    records.append(record("risk", event.pop("event_type"), 31, **event))
    snapshot = session_snapshot(records)
    view, = browser_reviews(tmp_path, [(snapshot, 2, "history-list")])
    assert view["times"] == [f"{t} s" for t in sorted({r.observed_at for r in emitted} | {26, 31})]
    for assessment in emitted:
        cell = view["priority"][view["times"].index(f"{assessment.observed_at} s")]
        assert cell.count(f"Event priority {assessment.score}/100") == 1
        assert assessment.level in cell
        assert ("Backend alert recorded" in cell) == assessment.alert
        for rule in assessment.evidence:
            if rule["rule"] == "decay":
                assert assessment.reasons[0] in cell
                assert f"adjustment {rule['points']} points" in cell
            else:
                assert f"+{rule['points']}" in cell
    assert {r.score for r in emitted} >= {35, 60, 55, 80, 50}
    assert "Recorded confirmation times (s) 0, 13" in "\n".join(view["priority"])
    assert "Outside → inside" in view["evidence"][0] and "debounce confirmed" in view["selected"]
    assert "Inside → outside" in view["evidence"][view["times"].index("11 s")]
    assert "Reference point (41, 27)" in view["selected"]
    loss = view["times"].index("26 s")
    assert "Recorded loss time 26 s" in view["evidence"][loss]
    assert "exact disappearance time is unknown" in view["evidence"][loss]
    assert "No assessment recorded here" in view["priority"][loss]
    assert "Risk state expired" in view["priority"][-1] and "unavailable" in view["priority"][-1]
    assert "gap" not in "\n".join(view["evidence"]).lower()
    assert "No assessment is shown between markers" in view["coverage"]


def test_uncertain_candidate_boundaries_and_missing_history(tmp_path):
    logger = IntrusionEventLogger(debounce_seconds=0.5)
    logger.update_track(7, (4, 2), True, 1, "person", .7, observation_time=0)
    candidate = logger.update_track(7, (4, 2), True, 2, "person", .7, observation_time=.5)
    assert candidate["confirmation"] == "uncertain"
    quality = dict(flags=["observation_gap", "decoded_frames_skipped"], skipped_decoded_frames=3,
                   interval_seconds=.42, detector_confidence=.7)
    raw = dict(candidate, fence_id="gate", observed_at=.5, time_base="video_seconds", quality=quality)
    selected = dict(event_view("intrusion", raw), epoch=0, fence_revision=1)
    assert selected["timestamp"] == candidate["timestamp"] and selected["reference_point"] == [4, 2]
    uncertain = RiskEngine().observe(7, "person", .5, uncertainty=candidate["uncertainty_reasons"])
    event = uncertain.to_dict()
    risk = record("risk", event.pop("event_type"), .5, **event)
    confirmed = RiskEngine().observe(7, "person", 20, restricted=True, confirmed=True).to_dict()
    later = record("risk", confirmed.pop("event_type"), 20, **confirmed)
    outsiders = [dict(selected, observed_at=88, **change) for change in (
        {"track":8}, {"time_base":"monotonic_decode"}, {"fence_id":"other"},
        {"fence_revision":2}, {"epoch":1})]
    # Place a duplicate at a different delivery sequence and UTC receipt time.
    events = [*outsiders, later, risk, selected, dict(selected, at="different receipt")]
    snapshot = session_snapshot(events)
    legacy = event_view("risk", dict(event_type="RISK_ASSESSMENT", track_id=7, score=35,
                                     level="MEDIUM", video_time_sec=.12))
    sparse = session_snapshot([legacy, dict(legacy, score=80)])
    truncated = session_snapshot([record("crossing", "LINE_CROSSING", t) for t in range(81)])
    view, old, cut, live = browser_reviews(tmp_path, [
        (snapshot, len(events), "events"), (sparse, 1, "history-list"),
        (truncated, 81, "events"), (snapshot, 2, "history-list")])
    assert view["times"] == ["0.5 s", "20 s"]
    assert view["selected"].count("Inside presence record") == view["evidence"][0].count("Inside presence record") == 1
    assert "Priority unavailable" in view["decision"] and "entry not observed" in view["decision"]
    assert "observation gap" in view["selected"] and "3 decoded frames skipped" in view["selected"]
    assert "unavailable" in view["priority"][0] and "Backend alert flag off" in view["priority"][0]
    assert "35/100" in view["priority"][1] and "Backend alert recorded" in view["priority"][1]
    assert old["times"] == ["Observation time unavailable"] and "frame-derived video time 0.12 s" in old["context"]
    assert "Record created" not in old["context"] and "Showing this record alone" in old["coverage"]
    assert "unavailable" in old["priority"][0] and "/100" not in old["priority"][0]
    assert "History truncated" in cut["coverage"] and cut["times"][0] == "1 s"
    assert "Line crossing" in cut["selected"] and "No assessment recorded here" in cut["priority"][-1]
    assert live["times"] == ["88 s"] and "Live monotonic seconds" in live["context"]


def test_same_time_observation_evicted_before_assessment(tmp_path):
    assessment = RiskEngine().observe(7, "person", 0, restricted=True, confirmed=True).to_dict()
    events = [record("intrusion", "INTRUSION", 0, confirmation="debounce_confirmed"),
              record("risk", assessment.pop("event_type"), 0, **assessment)]
    before = session_snapshot(events)
    events.extend(record("crossing", "ZONE_ENTRY", n, track_id=8) for n in range(1, 80))
    after = session_snapshot(events)
    assert after["historyTruncated"] and after["events"][-1]["sequence"] == 2
    full, retained = browser_reviews(tmp_path, [(s, 2, "history-list") for s in (before, after)])
    assert full["times"] == retained["times"] == ["0 s"]
    assert full["priority"] == retained["priority"]
    assert "debounce confirmed" in full["evidence"][0]
    assert retained["evidence"] == ["No fence observation in retained history"]


def test_invalid_policy_and_contributions_withhold_numeric_priority(tmp_path):
    risk = RiskEngine()
    entry = risk.observe(7, "person", 0, restricted=True, confirmed=True)
    risk.observe(7, "person", .5)
    repeat = risk.observe(7, "person", 1, restricted=True, confirmed=True)
    for stamp in range(2, 12):
        dwell = risk.observe(7, "person", stamp, restricted=True, confirmed=True)
    decay = risk.observe(7, "person", 12)

    def view(result):
        raw = result.to_dict()
        return record("risk", raw.pop("event_type"), raw["observed_at"], **raw)

    # Start each corruption from a genuine assessment with its original alert flag.
    cases = []
    def invalid(result, field, value=None, *, remove=False):
        event = view(result)
        obj = event
        for key in field[:-1]:
            obj = obj[key]
        if remove:
            del obj[field[-1]]
        else:
            obj[field[-1]] = value
        cases.append((field, event))

    for key in entry.policy:
        invalid(entry, ("policy", key), remove=True)
    for key in ("entry", "prolonged", "repeated"):
        invalid(entry, ("policy", "weights", key), remove=True)
    for key in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
        invalid(entry, ("policy", "levels", key), remove=True)
    invalid(entry, ("policy", "levels", "HIGH"), 20)
    invalid(entry, ("policy", "score_range"), [100, 0])
    invalid(entry, ("policy", "weights", "repeated"), "20")
    invalid(entry, ("policy", "decay_per_second"), 0)
    invalid(entry, ("policy", "repeat_count"), 1)
    invalid(entry, ("policy", "repeat_window_seconds"), -1)
    invalid(entry, ("reasons", 0), None)
    invalid(entry, ("evidence", 0, "confirmed_at"), remove=True)
    invalid(entry, ("evidence", 0, "confirmed_at"), "zero")
    invalid(dwell, ("evidence", 1, "dwell_seconds"), remove=True)
    invalid(dwell, ("evidence", 1, "dwell_seconds"), -1)
    for key in ("window_seconds", "entry_count", "confirmation_times"):
        invalid(repeat, ("evidence", 1, key), remove=True)
    invalid(repeat, ("evidence", 1, "confirmation_times"), [0, "one"])
    invalid(repeat, ("evidence", 1, "entry_count"), 3)
    for key in ("points_per_second", "seconds_since_exit", "exit_score", "points", "exit_contributions"):
        invalid(decay, ("evidence", 0, key), remove=True)
    invalid(decay, ("evidence", 0, "points_per_second"), 100)
    invalid(decay, ("evidence", 0, "seconds_since_exit"), -1)
    invalid(decay, ("evidence", 0, "exit_contributions", 0, "confirmed_at"), remove=True)

    reviews = browser_reviews(tmp_path, [(session_snapshot([event]), 1, "events") for _, event in cases])
    for (field, event), review in zip(cases, reviews, strict=True):
        cell, = review["priority"]
        assert "priority unavailable" in cell.lower(), field
        assert "/100" not in cell and "undefined" not in cell and "NaN" not in cell, field
        assert "Recorded confirmation times" not in cell and "At exit" not in cell, field
        assert ("Backend alert recorded" in cell) == event["alert"], field
        assert ("Backend alert flag off" in cell) == (not event["alert"]), field


def test_keyboard_review_after_refresh_and_eviction(tmp_path):
    # Playwright sends trusted keyboard input to the same installed Chromium as the DOM tests.
    playwright = pytest.importorskip("playwright.sync_api", reason="Install playwright for native keyboard tests")
    path = review_page(tmp_path, "<script>window.fetch = () => new Promise(() => {});</script>")
    events = [record("crossing", "ZONE_ENTRY", stamp, time_base="monotonic_decode") for stamp in (0, 8)]
    frame_only = record("crossing", "ZONE_ENTRY", None, frame_number=42)
    before = session_snapshot([*events, frame_only])
    survivors = [record("crossing", "ZONE_ENTRY", stamp) for stamp in range(10, 90)]
    after = session_snapshot([*events, frame_only, *survivors])
    no_buttons = session_snapshot([*events, frame_only, *[record("status", "TRACKING_RESET", t) for t in range(80)]])
    assert after["historyTruncated"] and no_buttons["historyTruncated"]

    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=chrome_executable())
        page = browser.new_page()
        page.goto(path.as_uri() + "#history")
        page.evaluate("s => render(s)", before)
        history = page.locator("#history-list")
        first = history.get_by_role("button", name="Review ZONE ENTRY for track 7, at 0 live monotonic seconds, record 1", exact=True)
        second = history.get_by_role("button", name="Review ZONE ENTRY for track 7, at 8 live monotonic seconds, record 2", exact=True)
        assert first.count() == second.count() == 1
        assert history.get_by_role("button", name="Review ZONE ENTRY for track 7, frame 42, record 3", exact=True).count() == 1

        for updated, target in [(before, first), (after, history.get_by_role("button").first),
                                (no_buttons, page.get_by_role("heading", name="Recent activity"))]:
            page.evaluate("s => render(s)", before)
            first.focus()
            page.keyboard.press("Enter")
            playwright.expect(page.get_by_role("dialog")).to_be_visible()
            page.evaluate("s => render(s)", updated)
            page.keyboard.press("Escape")
            playwright.expect(page.get_by_role("dialog")).to_be_hidden()
            playwright.expect(target).to_be_focused()
            assert target.evaluate("e => e.matches(':focus-visible') && getComputedStyle(e).outlineStyle !== 'none'")
        browser.close()
