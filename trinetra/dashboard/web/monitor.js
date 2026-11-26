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
  list.replaceChildren();
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "placeholder"; empty.textContent = emptyText;
    list.append(empty); return;
  }
  for (const [title, detail] of items) {
    const row = document.createElement("div");
    const name = document.createElement("b"), meta = document.createElement("span");
    row.className = "row"; name.textContent = title; meta.textContent = detail;
    row.append(name, meta); list.append(row);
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
  return [e.type.replaceAll("_", " "), fields.join(" · ")];
}

function priorityText(a) {
  const policy = a?.policy;
  const reasons = (a?.reasons || []).map(reason => reason.replaceAll("_", " "));
  const evidence = a?.evidence;
  const levels = policy?.levels;
  if (!policy?.weights || !policy.score_range || !levels || !Array.isArray(evidence) ||
      !Number.isInteger(a.score) || !(a.level in levels) ||
      !["confirmed", "observed_exit", "no_qualifying_event"].includes(a.confirmation) ||
      (a.score > 0 && !evidence.length)) {
    return [a?.confirmation === "uncertain" ? "Event priority unavailable (uncertain)" : "Event priority unavailable", ...reasons].join(" · ");
  }
  const [minimum, maximum] = policy.score_range;
  const applicable = ["CRITICAL", "HIGH", "MEDIUM", "LOW"].find(name => a.score >= levels[name]);
  const validPoints = evidence.every(item => {
    if (item.rule === "decay") {
      return Number.isInteger(item.points) && Number.isInteger(item.exit_score) &&
             Number.isFinite(item.seconds_since_exit) && Array.isArray(item.exit_contributions) &&
             item.exit_contributions.every(e => e.rule in policy.weights && policy.weights[e.rule] === e.points) &&
             Math.min(maximum, item.exit_contributions.reduce((sum, e) => sum + e.points, 0)) === item.exit_score;
    }
    return item.rule in policy.weights && Number.isInteger(item.points) && item.points === policy.weights[item.rule];
  });
  const explained = evidence.reduce((sum, item) => sum + item.points + (item.exit_score ?? 0), 0);
  if (!validPoints || a.level !== applicable || a.score < minimum || a.score !== Math.min(maximum, explained)) {
    return "Event priority unavailable (incomplete rule evidence)";
  }
  const lines = ["Event priority " + a.score + "/" + policy.score_range[1] + " · " +
                 a.level + " · " + a.confirmation.replaceAll("_", " ")];
  for (const [i, item] of evidence.entries()) {
    if (item.rule === "decay") {
      const original = item.exit_contributions.map(e => e.rule + " +" + e.points).join(", ");
      lines.push("At exit " + item.exit_score + " (" + original + "). After " +
                 item.seconds_since_exit.toFixed(2) + " s, adjustment " + item.points + " points.");
    } else {
      let line = reasons[i] + " +" + item.points;
      if (item.confirmed_at != null) line += " at observation time " + item.confirmed_at.toFixed(2) + " s";
      if (item.dwell_seconds != null) line += " after " + item.dwell_seconds + " s";
      if (item.entry_count != null) line += " (" + item.entry_count + " entries in " + item.window_seconds + " s)";
      lines.push(line);
    }
  }
  if (explained > maximum) lines.push("Contributions total " + explained + ", capped at " + maximum + ".");
  if (!evidence.length) lines.push("No qualifying event contributed points.");
  lines.push("Range " + policy.score_range.join("–") + " · " +
             Object.entries(levels).map(([name, threshold]) => name + " ≥" + threshold).join(" · "));
  lines.push("Exit decays " + policy.decay_per_second + " points/s, rounded up. On loss, current priority is unavailable. State expires after " +
             policy.track_ttl_seconds + " s absent. " + policy.repeat_count + " confirmed entries within " +
             policy.repeat_window_seconds + " s add " + policy.weights.repeated + " points once.");
  return lines.join("\n");
}

function render(s) {
  const previous = state;
  state = s;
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
