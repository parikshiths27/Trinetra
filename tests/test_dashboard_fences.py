"""Fence geometry, session isolation and real detector/tracker integration."""
from pathlib import Path
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from trinetra.dashboard.fences import FenceLibrary, geometry, source_key
from trinetra.zones.virtual_fence import BoundaryLine


def test_finite_crossing_touch_extension_and_reentry():
    line = BoundaryLine((4, 2), (4, 8))
    for y, expected in [(4, True), (1, False), (8, True), (9, False)]:
        line.history.clear()
        assert not line.observe(1, (2, y))
        assert not line.observe(1, (4, y))
        assert line.observe(1, (6, y)) == expected
        assert not line.observe(1, (7, y))
        assert line.observe(1, (1, y)) == expected
    line.history.clear()
    assert not any(line.observe(1, p) for p in [(2, 4), (4, 4), (2, 4)])
    assert not line.observe(2, (6, 4))  # Independent track


@pytest.mark.parametrize("kind,points", [
    ("line", [[.2,.2]]), ("line", [[0,0],[.0001,.0001]]),
    ("line", [[2,0],[1,1]]), ("line", [[float("nan"),0],[1,1]]),
    ("polygon", [[0,0],[1,1]]), ("polygon", [[0,0],[1,1],[1,0],[0,1]]),
    ("polygon", [[0,0],[.0001,0],[0,.0001]]),
])
def test_invalid_geometry(kind, points):
    with pytest.raises(ValueError):
        geometry({"name":"Gate", "kind":kind, "points":points}, [640,480])


def test_saved_fences_reconnect_stale_revisions_and_source_binding(tmp_path):
    path = tmp_path / "fences.sqlite3"
    camera = source_key("rtsp://user:secret@host:554/one")
    assert camera == source_key("rtsp://host:554/one")
    lib = FenceLibrary(path, camera, "run1")
    lib.initialize()
    definition = dict(revision=0, action="save", fixed=True, kind="line", points=[[0,0],[1,1]],
                      name="Gate", resolution=[640,480])
    with pytest.raises(ValueError):
        lib.update(dict(definition, fixed=False), [640,480])
    lib.update(definition, [640,480])
    fence = lib.state()["active"]
    with pytest.raises(RuntimeError):
        lib.update(definition, [640,480])
    second = FenceLibrary(path,camera,"run2")
    second.initialize()
    assert second.state()["active"] is None and second.state()["items"] == [fence]
    activate = dict(action="activate", id=fence["id"], fixed=True, resolution=[640,480], revision=1)
    with pytest.raises((ValueError, RuntimeError)):
        second.update(activate, [1280,720])
    second.update(activate,[640,480])
    second.update(dict(action="clear",revision=2),[640,480])
    assert second.state()["active"] is None and second.state()["items"] == [fence]
    second.update(dict(action="delete",revision=3,id=fence["id"]),[640,480])
    assert not second.state()["items"]
    other = FenceLibrary(path, source_key("rtsp://host:554/two"), "other")
    other.initialize()
    assert other.state()["revision"] == 0
    assert b"secret" not in path.read_bytes()


def test_real_detector_tracks_crossing_and_polygon_reentry(monkeypatch):
    from importlib.util import find_spec
    from scripts.run_live import parse_args
    from trinetra.dashboard.session import ROOT
    from trinetra.engine.live_runtime import build_engine
    from trinetra.zones.virtual_fence import compute_reference_point
    package = find_spec("ultralytics")
    if not package or not (ROOT / "models/detection/yolo11n.pt").is_file():
        pytest.skip("Local detector required")
    sample = Path(package.origin).parent / "assets/bus.jpg"
    if not sample.is_file():
        pytest.skip("Bundled public detector example required")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(ROOT / "outputs"))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    config = vars(parse_args(["--mode","surveillance","--risk","--device","cpu"]))
    events = []
    engine = build_engine(config, lambda kind, event: events.append((kind, event)))
    image = cv2.resize(cv2.imread(str(sample)), (360,480))
    stamp = 0
    def observe(offset):
        nonlocal stamp
        frame = cv2.warpAffine(image, np.float32([[1,0,offset],[0,1,0]]), (360,480))
        stamp += .2
        engine.process(frame, stamp)
    for _ in range(4):
        observe(0)
    track = next(t for t in engine.current_tracks if t["class_name"]=="person" and 20 < compute_reference_point(t["bbox"])[0] < 275)
    tid = track["track_id"]
    x = (compute_reference_point(track["bbox"])[0] + 14)/359
    def types():
        return [e["event_type"] for k,e in events if e.get("track_id")==tid and k in ("crossing","intrusion")]
    fence = dict(id="one", name="Test fence", resolution=[360,480], kind="line", points=[[x,0],[x,1]])
    engine.apply_fence(1,fence)
    path = [0,4,8,12,16,20,24,28,32] + [32]*10 + [28,24,20,16,12,8,4,0]
    for dx in path:
        observe(dx)
    assert types() == ["LINE_CROSSING","LINE_CROSSING"]
    assert engine.security.risk_cache[tid].score == 0
    events.clear()
    polygon = dict(fence, kind="polygon",points=[[x,0],[1,0],[1,1],[x,1]])
    engine.apply_fence(2,polygon)
    for dx in path + path[:19]:
        observe(dx)
    assert types() == ["ZONE_ENTRY","INTRUSION","ZONE_EXIT","ZONE_ENTRY","INTRUSION"]
    assert engine.security.risk_cache[tid].score == 55
    assert all(e.get("fence_id") == "one" for k,e in events if k in ("crossing","intrusion"))
    engine.reset_tracking("capture_reconnected")
    events.clear()
    observe(32)
    assert not [e for k,e in events if k=="crossing"]
    assert not any(a.score for a in engine.security.risk_cache.values())
    engine.process(cv2.resize(image,(180,240)), stamp+.2)
    assert engine.fence_suspended and engine.zone is None
    engine.security.close()


def test_browser_mapping_for_letterboxed_and_portrait_images(tmp_path):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if not Path(chrome).is_file():
        pytest.skip("Local Chromium browser required for SVG coordinate test")
    web = Path("trinetra/dashboard/web")
    html = (web/"index.html").read_text(encoding="utf-8")
    html = html.replace('href="/monitor.css"', 'href="monitor.css"').replace('src="/fences.js"', 'src="fences.js"')
    html = html.replace('<script defer src="/monitor.js"></script>', '')
    for filename in ("monitor.css","fences.js"):
        shutil.copyfile(web/filename, tmp_path/filename)
    script = """<script>
    window.addEventListener('load', () => {
      const svg = document.getElementById('fence-overlay');
      svg.removeAttribute('hidden');
      let ok = true;
      for (const [vw,vh,w,h] of [[800,450,640,480],[320,400,640,360],[360,203,480,640]]) {
        const box=document.getElementById('screen');
        box.style.width=vw+'px'; box.style.height=vh+'px'; box.style.minHeight='0';
        svg.setAttribute('viewBox','0 0 '+w+' '+h);
        const r=svg.getBoundingClientRect(), scale=Math.min(r.width/w,r.height/h);
        const x=r.left+(r.width-w*scale)/2, y=r.top+(r.height-h*scale)/2;
        const p=fenceEditor.imagePoint(svg,x+.23*w*scale,y+.77*h*scale,w,h);
        ok = ok && p && Math.abs(p[0]-.23)<.0001 && Math.abs(p[1]-.77)<.0001 &&
             fenceEditor.imagePoint(svg,x-2,y-2,w,h)===null;
      }
      document.body.dataset.mapping=ok ? 'passed' : 'failed';
    });
    </script>"""
    page = tmp_path/"mapping.html"
    page.write_text(html.replace("</body>",script+"</body>"),encoding="utf-8")
    result = subprocess.run([chrome,"--headless=new","--disable-gpu","--disable-background-networking",
        "--no-first-run","--user-data-dir="+str(tmp_path/"profile"),"--dump-dom",page.as_uri()],
        capture_output=True, timeout=30)
    assert b'data-mapping="passed"' in result.stdout


def test_browser_renders_backend_thresholds_decay_and_unavailable(tmp_path):
    from trinetra.dashboard.session import event_view
    from trinetra.risk.engine import RiskEngine, RiskRules

    chrome = shutil.which("chromium") or shutil.which("google-chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if not Path(chrome).is_file():
        pytest.skip("Local Chromium required to verify rendered assessment")
    risk = RiskEngine(RiskRules(levels=dict(LOW=0, MEDIUM=12, HIGH=50, CRITICAL=80)))
    active = risk.observe(3, "object", 0, restricted=True, confirmed=True)
    risk.observe(3, "object", .5)
    decay = risk.observe(3, "object", 1)
    uncertain = risk.observe(3, "object", 2, uncertainty=["entry_not_observed"])
    assessments = [event_view("risk", result.to_dict()) for result in (active, decay, uncertain)]
    assessments.append(dict(assessments[0], score=99))
    web = Path("trinetra/dashboard/web")
    html = (web / "index.html").read_text(encoding="utf-8")
    for name in ("fences.js", "monitor.js"):
        shutil.copyfile(web / name, tmp_path / name)
        html = html.replace('src="/' + name + '"', 'src="' + name + '"')
    script = """<script>
    window.fetch = () => new Promise(() => {});
    window.addEventListener("load", () => {
      rows("history-list", DATA.map(eventRow), "");
    });
    </script>""".replace("DATA", json.dumps(assessments))
    page = tmp_path / "review.html"
    page.write_text(html.replace("</body>", script + "</body>"), encoding="utf-8")
    result = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--disable-background-networking",
        "--no-first-run", "--user-data-dir="+str(tmp_path/"profile"), "--dump-dom", page.as_uri()],
        capture_output=True, timeout=30)
    dom = result.stdout.decode("utf-8")
    history = dom.split('id="history-list"', 1)[1].split("</section>", 1)[0]
    for fragment in ("35/100", "+35", "MEDIUM \u226512", "At exit 35", "adjustment -5 points",
                     "Event priority unavailable (uncertain)", "entry not observed", "incomplete rule evidence"):
        assert fragment in history
    assert "99/100" not in history
