"use strict";

const fenceEditor = (() => {
  const byId = id => document.getElementById(id);
  const overlay = byId("fence-overlay");
  let current = null, draft = null, libraryVersion = "", busy = false;
  const selected = () => current?.library?.items.find(f => f.id === byId("saved").value);

  // SVG and the object-fit:contain image use the same centered viewport.
  function imagePoint(svg, clientX, clientY, width, height) {
    const matrix = svg.getScreenCTM();
    if (!matrix) return null;
    const p = new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse());
    if (p.x < 0 || p.y < 0 || p.x > width || p.y > height) return null;
    return [p.x / width, p.y / height];
  }

  function message(text) { byId("fence-error").textContent = text; }

  function paint() {
    overlay.replaceChildren();
    overlay.toggleAttribute("hidden", !draft);
    byId("draft").hidden = !draft;
    if (!draft) return;
    const [w,h] = draft.resolution;
    overlay.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const pixels = draft.points.map(([x,y]) => [x*w,y*h]);
    const shape = document.createElementNS(overlay.namespaceURI, draft.kind === "line" ? "polyline" : "polygon");
    shape.setAttribute("points", pixels.map(p => p.join(",")).join(" "));
    overlay.append(shape);
    pixels.forEach(([x,y], i) => {
      const dot = document.createElementNS(overlay.namespaceURI, "circle");
      dot.setAttribute("cx", x); dot.setAttribute("cy", y);
      dot.setAttribute("r", Math.max(3,w*.006)); dot.dataset.vertex = i;
      overlay.append(dot);
    });
    byId("instruction").textContent = (draft.kind === "line" ? "Tap two endpoints." : "Tap at least three corners in perimeter order.") +
      " Drag a point to move it. Points: " + pixels.length;
  }

  function hasPicture() {
    const img = byId("video");
    return current?.state === "Live" && !img.hidden && current.resolution &&
           img.naturalWidth === current.resolution[0] && img.naturalHeight === current.resolution[1];
  }

  function controls() {
    const live = hasPicture() && current.library && !busy;
    const chosen = selected();
    byId("draw").disabled = !live || !!draft;
    byId("saved").disabled = !live || !!draft;
    for (const id of ["edit","activate","delete"]) byId(id).disabled = !live || !chosen || !!draft;
    byId("deactivate").disabled = !live || !!draft || (!current.library.active && current.mode === "detection-only" && !current.fenceSuspended);
    byId("fixed").disabled = !live;
    for (const id of ["save","cancel","undo","clear"]) byId(id).disabled = !live || !draft;
  }

  function update(s) {
    const sameSession = current?.session === s.session;
    if (!sameSession || s.state !== "Live" || (draft && String(draft.resolution) !== String(s.resolution))) {
      if (draft) message("The live view changed. Start a new drawing on the current frame.");
      draft = null; byId("fixed").checked = false; paint();
    }
    current = s;
    const version = s.session + ":" + s.library?.revision;
    if (version !== libraryVersion) {
      const select = byId("saved");
      const previous = sameSession ? select.value : "";
      select.replaceChildren(new Option("Choose a fence",""));
      for (const f of s.library?.items || []) select.add(new Option(f.name + " (" + f.kind + ")", f.id));
      select.value = [...select.options].some(o => o.value === previous) && previous ? previous : s.library?.active?.id || "";
      libraryVersion = version;
    }
    const active = s.library?.active;
    byId("fence-state").textContent = s.state !== "Live" ? "Camera offline" : s.fenceSuspended ?
      "Suspended - recheck camera view" : s.library?.selectionRevision > s.fenceRevision ?
      "Applying on next frame" : active ? "Active - " + active.name : s.mode === "polygon" ? "Startup polygon" : "No active fence";
    controls();
  }

  function begin(fence) {
    message("");
    draft = {id:fence?.id || null, kind:fence?.kind || "polygon", resolution:[...current.resolution],
             revision:current.library.revision, points:[]};
    if (fence && String(fence.resolution) === String(current.resolution)) draft.points = fence.points.map(p => [...p]);
    byId("kind").value = draft.kind;
    byId("fence-name").value = fence?.name || "";
    paint(); controls();
  }

  let dragging = null;
  overlay.addEventListener("pointerdown", event => {
    if (!draft || busy || !hasPicture() || event.button !== 0) return;
    const p = imagePoint(overlay, event.clientX, event.clientY, ...draft.resolution);
    if (!p) { message("Place points inside the camera image."); return; }
    message("");
    const vertex = event.target.dataset.vertex;
    if (vertex !== undefined) {
      dragging = {index:Number(vertex), pointer:event.pointerId};
      overlay.setPointerCapture(event.pointerId);
    } else if (draft.points.length < (draft.kind === "line" ? 2 : 64)) {
      draft.points.push(p); paint();
    } else message("Move an existing point or undo the last point.");
  });
  overlay.addEventListener("pointermove", event => {
    if (!draft || !dragging || dragging.pointer !== event.pointerId) return;
    const p = imagePoint(overlay,event.clientX,event.clientY,...draft.resolution);
    if (p) { draft.points[dragging.index] = p; paint(); }
  });
  overlay.addEventListener("lostpointercapture", () => { dragging = null; });

  async function submit(action) {
    if (busy || !hasPicture()) return;
    if (["save","activate"].includes(action) && !byId("fixed").checked) {
      message("Confirm that the camera view is fixed."); return;
    }
    if (action === "delete" && !confirm("Delete this saved fence from this camera?")) return;
    const payload = {action, session:current.session, revision:draft?.revision ?? current.library.revision,
                     resolution:current.resolution, id:selected()?.id, fixed:byId("fixed").checked};
    if (action === "save") Object.assign(payload, draft, {name:byId("fence-name").value});
    busy = true; controls(); message("");
    try {
      const res = await fetch("/api/fences", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
      const data = await res.json();
      if (!res.ok) throw Error(data.error);
      draft = null; paint(); update(data);
      if (action === "save" || action === "activate") byId("saved").value = data.library.active.id;
    } catch (e) { message(e.message || "Fence update failed."); }
    finally { busy = false; controls(); }
  }
  byId("saved").onchange = controls;
  byId("draw").onclick = () => begin(null);
  byId("edit").onclick = () => begin(selected());
  byId("kind").onchange = () => { draft.kind = byId("kind").value; draft.points = []; paint(); };
  byId("cancel").onclick = () => { draft = null; message(""); paint(); controls(); };
  byId("undo").onclick = () => { draft.points.pop(); paint(); };
  byId("clear").onclick = () => { draft.points = []; paint(); };
  for (const [id,action] of [["save","save"],["activate","activate"],["delete","delete"],["deactivate","clear"]]) {
    byId(id).onclick = () => submit(action);
  }
  return {update, imagePoint, offline:() => update({...current,state:"Error"})};
})();
