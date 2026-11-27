"use strict";
const $ = id => document.getElementById(id);
const clock = at => at ? new Date(at).toLocaleTimeString([], {hour12:false}) : "—";
let state = null, busy = false, version = 0, streamSession = null;
let retryAt = 0;

function navigate() {
  const history = location.hash === "#history";
  $("history").hidden = !history;
  $("monitor").hidden = history;
  for (const [id, active] of [["monitor-nav", !history], ["history-nav", history]]) {
    if (active) $(id).setAttribute("aria-current", "page");
    else $(id).removeAttribute("aria-current");
  }
}
window.addEventListener("hashchange", navigate);
navigate();

function rows(container, items, emptyText) {
  const list = $(container);
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.sequence : null;
  list.replaceChildren();
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "placeholder"; empty.textContent = emptyText;
    list.append(empty); return;
  }
  for (const [title, detail, event] of items) {
    const row = document.createElement("div");
    const name = document.createElement("b"), meta = document.createElement("span");
    row.className = "row"; name.textContent = title; meta.textContent = detail;
    if (event && isReviewEvent(event)) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "review-event";
      button.textContent = title;
      button.setAttribute("aria-label", eventButtonName(title, event));
      button.setAttribute("aria-haspopup", "dialog");
      button.dataset.sequence = event.sequence;
      button.onclick = () => openTimeline(state, event, container);
      name.replaceChildren(button);
    }
    row.append(name, meta); list.append(row);
    if (focused && focused === name.firstElementChild?.dataset.sequence) {
      name.firstElementChild.focus({preventScroll:true});
    }
  }
}

function stopImage() {
  streamSession = null;
  $("video").removeAttribute("src");
  $("video").hidden = true;
  $("empty").hidden = false;
}

function video(s) {
  if (s.state !== "Live") {
    if (streamSession || $("video").hasAttribute("src")) stopImage();
    return;
  }
  if (streamSession !== s.session && Date.now() >= retryAt) {
    streamSession = s.session;
    $("video").hidden = false;
    $("empty").hidden = true;
    $("video").src = "/api/stream?" + encodeURIComponent(s.session);
  }
}
$("video").addEventListener("error", () => {
  if (!streamSession) return;
  stopImage(); retryAt = Date.now() + 1500;
  $("empty-title").textContent = "Reconnecting video";
  $("empty-text").textContent = "Waiting for the next annotated frame.";
});

function eventRow(e) {
  const fields = [clock(e.at)];
  if (e.track != null) fields.push("#" + e.track);
  if (e.kind === "face") fields.push(e.status === "possible_match" ? "Possible " + e.label : "Unknown");
  if (e.fence_name) fields.push(e.fence_name);
  if (e.kind === "risk") fields.push(priorityText(e));
  else {
    if (e.confirmation) fields.push(e.confirmation.replaceAll("_", " "));
    if (e.reason) fields.push(e.reason.replaceAll("_", " "));
    const flags = new Set([...(e.quality?.flags || []), ...(e.quality?.contact_flags || []), ...(e.uncertainty_reasons || [])]);
    for (const flag of flags) fields.push(flag.replaceAll("_", " "));
    if (e.quality?.detector_confidence != null) fields.push("Detector confidence " + e.quality.detector_confidence.toFixed(2));
    if (e.quality?.skipped_decoded_frames) fields.push(e.quality.skipped_decoded_frames + " decoded frames skipped");
  }
  return [e.type.replaceAll("_", " "), fields.join(" · "), e];
}

const priorityLevels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"];
const contributionRules = ["entry", "prolonged", "repeated"];
const scorePoints = value => Number.isInteger(value) && value >= 0 && value <= 100;

function validPolicy(policy) {
  if (!policy || !Array.isArray(policy.score_range) || policy.score_range.length !== 2 ||
      policy.score_range[0] !== 0 || policy.score_range[1] !== 100) return false;
  const thresholds = priorityLevels.map(name => policy.levels?.[name]);
  return thresholds[0] === 0 &&
    thresholds.every((n, i) => scorePoints(n) && (i === 0 || n > thresholds[i-1])) &&
    contributionRules.every(rule => scorePoints(policy.weights?.[rule])) &&
    ["dwell_seconds", "repeat_window_seconds", "cooldown_seconds", "decay_per_second", "track_ttl_seconds"]
      .every(key => Number.isFinite(policy[key]) && policy[key] > 0) &&
    Number.isInteger(policy.repeat_count) && policy.repeat_count >= 2 && policy.repeat_count <= 64;
}

function validContribution(item, policy) {
  if (!item || !contributionRules.includes(item.rule) || item.points !== policy.weights[item.rule]) return false;
  switch (item.rule) {
    case "entry":
      return Number.isFinite(item.confirmed_at);
    case "prolonged":
      return Number.isFinite(item.dwell_seconds) && item.dwell_seconds >= 0;
    case "repeated": {
      const times = item.confirmation_times;
      return Number.isInteger(item.entry_count) && item.entry_count >= policy.repeat_count && item.entry_count <= 64 &&
        item.window_seconds === policy.repeat_window_seconds && Array.isArray(times) &&
        times.length === item.entry_count && times.every((t, i) => Number.isFinite(t) && (i === 0 || t > times[i-1])) &&
        times[times.length-1] - times[0] <= item.window_seconds;
    }
  }
}

function validContributions(items, policy) {
  return Array.isArray(items) && items.every(item => validContribution(item, policy)) &&
    new Set(items.map(item => item.rule)).size === items.length;
}

function validDecay(item, policy) {
  return item?.rule === "decay" && scorePoints(item.exit_score) && item.exit_score > 0 &&
    Number.isInteger(item.points) && item.points <= 0 && item.points >= -item.exit_score &&
    Number.isFinite(item.seconds_since_exit) && item.seconds_since_exit >= 0 &&
    item.points_per_second === policy.decay_per_second && validContributions(item.exit_contributions, policy) &&
    Math.min(policy.score_range[1], item.exit_contributions.reduce((sum, e) => sum + e.points, 0)) === item.exit_score;
}

function priorityText(a, timeline = false) {
  const policy = a?.policy;
  if (!validPolicy(policy) || !scorePoints(a.score) || !priorityLevels.includes(a.level) ||
      !["confirmed", "observed_exit", "no_qualifying_event"].includes(a.confirmation)) {
    const reasons = Array.isArray(a?.reasons) ? a.reasons.filter(r => typeof r === "string") : [];
    const label = a?.confirmation === "uncertain" ? "Event priority unavailable (uncertain)" : "Event priority unavailable";
    return [label, ...reasons.map(r => r.replaceAll("_", " "))].join(" · ");
  }
  const evidence = a.evidence;
  const reasons = a.reasons;
  const decay = a.confirmation === "observed_exit";
  if (!Array.isArray(evidence) || !Array.isArray(reasons) || reasons.length !== evidence.length ||
      !reasons.every(r => typeof r === "string" && r.trim()) ||
      (a.confirmation === "no_qualifying_event" && evidence.length !== 0) ||
      (decay ? evidence.length !== 1 || !validDecay(evidence[0], policy) : !validContributions(evidence, policy))) {
    return "Event priority unavailable (incomplete rule evidence)";
  }
  const maximum = policy.score_range[1];
  const explained = decay ? evidence[0].exit_score + evidence[0].points : evidence.reduce((sum, e) => sum + e.points, 0);
  const applicable = priorityLevels.findLast(name => a.score >= policy.levels[name]);
  if (a.level !== applicable || a.score !== Math.min(maximum, explained)) {
    return "Event priority unavailable (incomplete rule evidence)";
  }
  const lines = ["Event priority " + a.score + "/" + policy.score_range[1] + " · " +
                 a.level + " · " + a.confirmation.replaceAll("_", " ")];
  for (const [i, item] of evidence.entries()) {
    if (item.rule === "decay") {
      const original = item.exit_contributions.map(e => e.rule + " +" + e.points).join(", ");
      lines.push("At exit " + item.exit_score + " (" + original + "). After " +
                 item.seconds_since_exit.toFixed(2) + " s, adjustment " + item.points + " points.");
      if (timeline) lines.push(reasons[i]);
    } else {
      let line = reasons[i].replaceAll("_", " ") + " +" + item.points;
      if (item.rule === "entry") line += " at observation time " + item.confirmed_at.toFixed(2) + " s";
      if (item.rule === "prolonged") line += " after " + item.dwell_seconds + " s";
      if (item.rule === "repeated") line += " (" + item.entry_count + " entries in " + item.window_seconds + " s)";
      lines.push(line);
      if (timeline && item.rule === "repeated") lines.push("Recorded confirmation times (s) " + item.confirmation_times.join(", "));
    }
  }
  if (explained > maximum) lines.push("Contributions total " + explained + ", capped at " + maximum + ".");
  if (!evidence.length) lines.push("No qualifying event contributed points.");
  lines.push("Range " + policy.score_range.join("–") + " · " +
             priorityLevels.map(name => name + " ≥" + policy.levels[name]).join(" · "));
  lines.push("Exit decays " + policy.decay_per_second + " points/s, rounded up. On loss, current priority is unavailable. State expires after " +
             policy.track_ttl_seconds + " s absent. " + policy.repeat_count + " confirmed entries within " +
             policy.repeat_window_seconds + " s add " + policy.weights.repeated + " points once.");
  return lines.join("\n");
}

const evidenceLabels = {
  ZONE_ENTRY: "Outside → inside transition",
  ZONE_EXIT: "Inside → outside transition",
  LINE_CROSSING: "Line crossing",
  INTRUSION: "Inside presence record",
  TRACK_OBSERVATION_LOST: "Recorded track loss"
};
const sourceClocks = {monotonic_decode:"Live monotonic seconds", video_seconds:"Video media seconds"};

function isReviewEvent(e) {
  return ["intrusion", "crossing"].includes(e.kind) ||
         (e.kind === "status" && e.type === "TRACK_OBSERVATION_LOST") ||
         (e.kind === "risk" && ["RISK_ASSESSMENT", "RISK_TRACK_EXPIRED"].includes(e.type));
}

function hasSourceTime(e) {
  return Object.hasOwn(sourceClocks, e.time_base) && Number.isFinite(e.observed_at);
}

function eventButtonName(title, event) {
  const parts = ["Review " + title + " for track " + (event.track ?? "unknown")];
  if (hasSourceTime(event)) parts.push("at " + event.observed_at + " " + sourceClocks[event.time_base].toLowerCase());
  else if (Number.isInteger(event.frame_number)) parts.push("frame " + event.frame_number);
  else if (Number.isFinite(event.video_time_sec)) parts.push("frame-derived video time " + event.video_time_sec + " s");
  if (Number.isInteger(event.sequence)) parts.push("record " + event.sequence);
  return parts.join(", ");
}

function canAlign(session, e) {
  return Boolean(session && e.fence_id && Number.isInteger(e.track) && hasSourceTime(e) &&
                 Number.isInteger(e.fence_revision) && Number.isInteger(e.epoch));
}

// The parent supplies one session's retained event stream. Sequence and receipt time
// identify a dashboard delivery. Only source fields establish a duplicate record.
function sourceKey(e) {
  const {sequence, at, ...source} = e;
  if (e.kind === "risk" && e.event_id) delete source.timestamp;
  return JSON.stringify(source, (_, value) => {
    if (value && typeof value === "object" && !Array.isArray(value)) {
      return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)));
    }
    return value;
  });
}

function reviewColumns(s, selected) {
  const records = canAlign(s.session, selected) ? s.events.filter(e =>
    isReviewEvent(e) && hasSourceTime(e) && e.track === selected.track &&
    e.time_base === selected.time_base && e.fence_id === selected.fence_id &&
    e.epoch === selected.epoch && e.fence_revision === selected.fence_revision
  ).sort((a,b) => a.observed_at - b.observed_at || a.sequence - b.sequence) : [selected];
  const columns = new Map(), seen = new Set();
  const selectedKey = sourceKey(selected);
  for (const e of records) {
    const key = sourceKey(e);
    if (seen.has(key)) continue;
    seen.add(key);
    const stamp = hasSourceTime(e) ? e.observed_at : null;
    if (!columns.has(stamp)) columns.set(stamp, []);
    columns.get(stamp).push({event:e, selected:key === selectedKey});
  }
  return columns;
}

function evidenceText(e) {
  const parts = [evidenceLabels[e.type] ?? e.type];
  if (e.type === "TRACK_OBSERVATION_LOST") {
    parts.push(hasSourceTime(e) ? "Recorded loss time " + e.observed_at + " s" : "Recorded loss time unavailable");
    parts.push("Track absent from the processed frame. The exact disappearance time is unknown.");
  }
  if (e.confirmation) parts.push(e.confirmation.replaceAll("_", " "));
  else if (e.kind === "intrusion" || e.kind === "crossing") parts.push("Confirmation unavailable");
  if (e.reason) parts.push(e.reason.replaceAll("_", " "));
  const q = e.quality;
  const reasons = new Set([...(e.uncertainty_reasons || []), ...(q?.flags || []), ...(q?.contact_flags || [])]);
  for (const reason of reasons) parts.push(reason.replaceAll("_", " "));
  if (q?.skipped_decoded_frames > 0) parts.push(q.skipped_decoded_frames + " decoded frames skipped");
  if (Number.isFinite(q?.interval_seconds)) parts.push("Recorded observation interval " + q.interval_seconds + " s");
  if (Number.isFinite(q?.previous_confidence)) parts.push("Previous detector confidence " + q.previous_confidence);
  const confidence = q?.detector_confidence ?? e.confidence;
  if (Number.isFinite(confidence)) parts.push("Detector confidence " + confidence);
  if (e.frame_number != null) parts.push("Frame " + e.frame_number);
  if (Array.isArray(e.reference_point)) parts.push("Reference point (" + e.reference_point.join(", ") + ")");
  return parts.join("\n");
}

function assessmentText(e) {
  const parts = [priorityText(e, true)];
  if (e.type === "RISK_TRACK_EXPIRED") parts.unshift("Risk state expired");
  if (e.alert === true) parts.push("Backend alert recorded");
  if (e.alert === false) parts.push("Backend alert flag off");
  return parts.join("\n");
}

let timelineOpener = null;
$("timeline").addEventListener("close", () => {
  if (timelineOpener && timelineOpener.session === state?.session) {
    const list = $(timelineOpener.container);
    const buttons = list.querySelectorAll(".review-event");
    const original = [...buttons].find(b => b.dataset.sequence === String(timelineOpener.sequence));
    const target = original ?? buttons[0] ?? $(list.id + "-heading");
    target.focus();
  }
  timelineOpener = null;
});

function openTimeline(s, selected, container) {
  timelineOpener = {session:s.session, sequence:selected.sequence, container};
  const context = ["Session " + (s.session || "unavailable"), "Track " + (selected.track ?? "unavailable"),
                   selected.fence_name || selected.fence_id || "Fence unavailable",
                   sourceClocks[selected.time_base] ?? "Source clock unavailable"];
  if (Number.isInteger(selected.fence_revision)) context.push("Fence revision " + selected.fence_revision);
  if (Number.isInteger(selected.epoch)) context.push("Tracking epoch " + selected.epoch);
  if (selected.timestamp) context.push("Record created " + selected.timestamp);
  if (!hasSourceTime(selected) && Number.isFinite(selected.video_time_sec)) {
    context.push("Recorded frame-derived video time " + selected.video_time_sec + " s");
  }
  $("timeline-context").textContent = context.join(" · ");
  const decision = [selected.type.replaceAll("_", " ")];
  if (selected.confirmation) decision.push(selected.confirmation.replaceAll("_", " "));
  if (selected.confirmation === "uncertain") {
    decision.push("Priority unavailable", ...(selected.uncertainty_reasons || selected.reasons || []));
  }
  $("timeline-decision").textContent = decision.join(" · ").replaceAll("_", " ");
  const aligned = canAlign(s.session, selected);
  const coverage = ["Incomplete history. Only emitted records are shown. No assessment is shown between markers."];
  if (s.historyTruncated) coverage.push("History truncated. Earlier session records have rolled off.");
  if (!aligned) coverage.push("Missing source time or track, fence, or session context. Showing this record alone.");
  $("timeline-coverage").textContent = coverage.join(" ");

  const rows = ["timeline-times", "timeline-evidence", "timeline-priority"].map($);
  for (const row of rows) row.replaceChildren(row.firstElementChild);
  let selectedMarker;
  for (const [stamp, entries] of reviewColumns(s, selected)) {
    const time = document.createElement("th");
    time.scope = "col";
    time.textContent = stamp == null ? "Observation time unavailable" : stamp + " s";
    rows[0].append(time);
    const observed = rows[1].insertCell(), priority = rows[2].insertCell();
    for (const {event, selected:isSelected} of entries) {
      const marker = document.createElement("p");
      marker.textContent = event.kind === "risk" ? assessmentText(event) : evidenceText(event);
      if (isSelected) {
        marker.prepend("Selected record · ");
        marker.className = "selected-record";
        selectedMarker = marker;
      }
      (event.kind === "risk" ? priority : observed).append(marker);
    }
    if (!observed.childElementCount) observed.textContent = "No fence observation in retained history";
    if (!priority.childElementCount) {
      const uncertain = entries.some(({event}) => event.confirmation === "uncertain");
      const missing = aligned ? "No assessment recorded here" : "No assessment can be linked to this record";
      priority.textContent = (uncertain ? "Priority unavailable. " : "") + missing;
    }
  }
  $("timeline").showModal();
  selectedMarker?.scrollIntoView({block:"nearest", inline:"center"});
}

function render(s) {
  const previous = state;
  state = s;
  if ($("timeline").open && previous?.session !== s.session) $("timeline").close();
  $("state").textContent = s.state; $("state").dataset.state = s.state;
  $("empty-title").textContent = {Disconnected:"Camera disconnected",Connecting:"Connecting to camera",Error:"Camera unavailable",Live:"Receiving video"}[s.state];
  $("empty-text").textContent = s.message;
  $("mode").textContent = s.fenceSuspended ? "Fence suspended" : s.mode === "line" ? "Line monitoring" : s.mode === "polygon" ? "Polygon zone active" : "Zone monitoring off";
  $("risk-state").textContent = !s.riskEnabled ? "Off" : s.riskAvailable ? "Available" : "Unavailable";
  fenceEditor.update(s);
  $("last").textContent = clock(s.lastFrame);
  $("resolution").textContent = s.resolution ? s.resolution.join(" × ") : "—";
  $("frames").textContent = s.frames ?? "—";
  $("drops").textContent = s.dropped ?? "—";
  $("intrusions").textContent = s.intrusions ?? "—";
  $("face-state").textContent = !s.running || !s.faceRequested ? "Off" : s.faceEnabled ? "Enabled" : s.state === "Live" ? "Unavailable" : "Requested";
  $("track-count").textContent = s.state === "Live" ? s.detected + " detected · " + s.tracks.length + " tracked" : "—";
  $("source-hint").textContent = s.sourceConfigured ? "Leave blank to use the camera configured on this computer." : "Use the stream address from your phone camera app.";
  $("source").required = !s.sourceConfigured && !s.running;
  $("source").disabled = s.running || busy;
  $("faces").disabled = s.running || busy;
  if (s.running) $("faces").checked = s.faceRequested;
  else if (previous?.running) $("faces").checked = false;
  $("control").textContent = s.stopping ? "Disconnecting…" : s.running ? "Disconnect camera" : "Connect camera";
  $("control").disabled = s.stopping || busy;
  rows("tracks", s.tracks.map(t => {
    let detail = "Track #" + t.id;
    if (t.class === "person" && s.faceRequested) {
      detail += " · " + (!t.face ? "No face observation" : t.face.status === "possible_match" ? "Possible " + t.face.label : "Unknown");
    }
    if (s.riskEnabled) detail += "\n" + priorityText(t.risk);
    return [t.class, detail];
  }), s.state === "Live" ? "No active tracks in this frame." : "Tracks appear when the camera is live.");
  rows("events", s.events.slice(0, 5).map(eventRow), "No events in this session.");
  const history = [...s.activity.map(a => ({at:a.at, row:[a.detail, clock(a.at)]})),
                   ...s.events.map(e => ({at:e.at, row:eventRow(e)}))];
  history.sort((a,b) => Date.parse(b.at) - Date.parse(a.at));
  rows("history-list", history.map(e => e.row), "No session activity yet.");
  video(s);
}

function feedback(message) {
  $("problem").textContent = message; $("problem").hidden = !message;
}
function offline() {
  fenceEditor.offline(); $("risk-state").textContent = "Unavailable";
  stopImage(); $("state").textContent = "Error"; $("state").dataset.state = "Error";
  $("empty-title").textContent = "Dashboard service unavailable";
  $("empty-text").textContent = "Waiting to reconnect to the local server.";
  $("control").disabled = true; $("track-count").textContent = "—";
  $("face-state").textContent = "Unavailable";
  rows("tracks", [], "Current tracks unavailable.");
}
async function poll() {
  const ticket = version;
  try {
    const res = await fetch("/api/status", {signal:AbortSignal.timeout(4000)});
    if (!res.ok) throw Error();
    const info = await res.json();
    if (!busy && version === ticket) render(info);
  } catch { if (!busy && version === ticket) offline(); }
  setTimeout(poll, 850);
}
$("setup").addEventListener("submit", async e => {
  e.preventDefault();
  if (busy || !state) return;
  busy = true; version++; $("control").disabled = true; feedback("");
  const disconnect = state.running;
  const body = disconnect ? {} : {source:$("source").value.trim(), faceConsent:$("faces").checked};
  try {
    const res = await fetch("/api/" + (disconnect ? "disconnect" : "connect"),
      {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "Request failed.");
    if (!disconnect) $("source").value = "";
    busy = false; render(data);
  } catch (err) { feedback(err.message || "Local dashboard unavailable."); }
  finally { busy = false; version++; if (state) $("control").disabled = state.stopping; }
});
poll();
