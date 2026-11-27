"""Loopback integration: real RTSP/H.264 decode, local YOLO/ByteTrack and HTTP JPEG.
Uses a bundled public detector example for the test camera only, never in the UI.
"""
from fractions import Fraction
import json
from pathlib import Path
import re
import socket
import socketserver
import struct
import threading
import time
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from trinetra.dashboard.server import DashboardServer
from trinetra.dashboard.session import ROOT


def rtp_stream(nals, channel, frame_number, sequence):
    timestamp = frame_number * 9000
    payloads = []
    for nal in nals:
        if len(nal) <= 1200:
            payloads.append(nal)
            continue
        for offset in range(1, len(nal), 1198):
            chunk = nal[offset:offset + 1198]
            flags = (128 if offset == 1 else 0) | (64 if offset + len(chunk) == len(nal) else 0)
            payloads.append(bytes([(nal[0] & 224) | 28, flags | (nal[0] & 31)]) + chunk)
    for i, payload in enumerate(payloads):
        marker = 128 if i == len(payloads) - 1 else 0
        packet = struct.pack("!BBHII", 128, 96 | marker, sequence % 65536, timestamp, 12345) + payload
        yield struct.pack("!BBH", 36, channel, len(packet)) + packet
        sequence += 1


def rtsp_fixture(nals):
    class Camera(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(10)
            base = f"rtsp://127.0.0.1:{self.server.server_address[1]}/test/"
            channel = 0
            try:
                while request := self.rfile.readline():
                    method = request.split()[0]
                    headers = {}
                    while (line := self.rfile.readline().strip()):
                        key, val = line.decode().split(":", 1)
                        headers[key.lower()] = val.strip()
                    extra, body = "", b""
                    if method == b"OPTIONS":
                        extra = "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"
                    elif method == b"DESCRIBE":
                        extra = f"Content-Type: application/sdp\r\nContent-Base: {base}\r\n"
                        body = ("v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=Dashboard test\r\n"
                                "c=IN IP4 127.0.0.1\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\n"
                                "a=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1\r\na=control:trackID=0\r\n").encode()
                    elif method == b"SETUP":
                        match = re.search(r"interleaved=(\d+)-", headers["transport"])
                        if not match:
                            return
                        channel = int(match[1])
                        extra = f"Transport: {headers['transport']}\r\nSession: 12345\r\n"
                    elif method == b"PLAY":
                        extra = f"Session: 12345\r\nRTP-Info: url={base}trackID=0;seq=0;rtptime=0\r\n"
                    response = f"RTSP/1.0 200 OK\r\nCSeq: {headers['cseq']}\r\n{extra}Content-Length: {len(body)}\r\n\r\n"
                    self.wfile.write(response.encode() + body)
                    if method == b"PLAY":
                        sequence = 0
                        for frame in range(300):
                            for data in rtp_stream(nals, channel, frame, sequence):
                                self.wfile.write(data)
                                sequence += 1
                            time.sleep(.1)
                        return
            except (OSError, ValueError):
                return
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Camera)
    server.daemon_threads = True
    return server


def test_real_rtsp_to_annotated_mjpeg(tmp_path):
    av = pytest.importorskip("av")
    from importlib.util import find_spec
    from scripts.run_live import parse_args
    spec = find_spec("ultralytics")
    if not spec or not (ROOT / "models/detection/yolo11n.pt").is_file():
        pytest.skip("Requires the existing local detector")
    sample = Path(spec.origin).parent / "assets/bus.jpg"
    if not sample.is_file() or "libx264" not in av.codecs_available:
        pytest.skip("Requires the bundled public example and test encoder")
    image = cv2.resize(cv2.imread(str(sample)), (480, 640))
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height, encoder.pix_fmt = 480, 640, "yuv420p"
    encoder.time_base = Fraction(1, 10)
    encoder.options = {"preset":"ultrafast", "tune":"zerolatency", "crf":"28"}
    encoded = b"".join(bytes(p) for p in encoder.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
    nals = [n for n in re.split(b"\x00\x00(?:\x00)?\x01", encoded) if n]
    assert nals
    config = vars(parse_args(["--mode","surveillance","--device","cpu","--seconds","30","--capture-retries","0","--risk"]))
    with rtsp_fixture(nals) as camera, DashboardServer(0, config) as app:
        app.session.output_root = tmp_path
        for server in (camera, app):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{app.server_port}"
        def post(action, data):
            req = Request(url + "/api/" + action, data=json.dumps(data).encode(),
                          headers={"Origin":url, "Content-Type":"application/json"})
            return json.load(urlopen(req, timeout=5))
        try:
            address = f"rtsp://127.0.0.1:{camera.server_address[1]}/test"
            assert post("connect", {"source":address})["state"] == "Connecting"
            deadline = time.monotonic() + 65
            while time.monotonic() < deadline:
                state = json.load(urlopen(url + "/api/status", timeout=3))
                if state["state"] == "Error":
                    pytest.fail(state["message"])
                if state["tracks"] and state["state"] == "Live":
                    break
                time.sleep(.2)
            assert state["state"] == "Live" and state["detected"] >= 1
            assert any(track["class"] == "person" for track in state["tracks"])
            assert not state["faceEnabled"] and all(t["face"] is None for t in state["tracks"])
            with urlopen(url + "/api/stream?" + state["session"], timeout=3) as stream:
                assert stream.readline().strip() == b"--trinetra"
                assert b"image/jpeg" in stream.readline()
                size = int(stream.readline().split(b":")[1])
                stream.readline()
                jpeg = cv2.imdecode(np.frombuffer(stream.read(size), np.uint8), cv2.IMREAD_COLOR)
                assert jpeg.shape == image.shape
                # The engine paints an opaque dark HUD over the decoded source.
                assert abs(int(jpeg[44, 440, 0]) - 20) < 10
            # Edit the running camera; confirm the worker acknowledges the saved geometry
            # and supplies real intrusion/risk evidence through the public endpoint.
            saved = post("fences", dict(action="save", kind="polygon", name="Fixture perimeter",
                session=state["session"], revision=state["library"]["revision"], fixed=True,
                resolution=state["resolution"], points=[[0,0],[1,0],[1,1],[0,1]]))
            zone = saved["library"]["active"]
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                state = json.load(urlopen(url + "/api/status", timeout=3))
                if any(e["type"] == "INTRUSION" for e in state["events"]):
                    break
                time.sleep(.15)
            assert state["fenceRevision"] == saved["library"]["selectionRevision"]
            assert state["mode"] == "polygon" and state["riskAvailable"]
            risk = next(e for e in state["events"] if e["type"] == "RISK_ASSESSMENT")
            assert risk["fence_id"] == zone["id"] and risk["fence_name"] == zone["name"]
            assert risk["at"] and risk["track"] is not None and risk["score"] is None
            assert risk["confirmation"] == "uncertain" and not risk["alert"]
            assert any(e["type"] == "INTRUSION" and e["confirmation"] == "uncertain"
                       and "entry_not_observed" in e["uncertainty_reasons"] for e in state["events"])
            post("disconnect", {})
            with app.session.changed:
                assert app.session.changed.wait_for(lambda: app.session.worker is None, timeout=24)
            assert app.session.snapshot()["state"] == "Disconnected"
            summary = json.loads((app.session.directory / "summary.json").read_text())
            means = {k: summary["metrics"][k]["mean"] for k in (
                "object_inference_ms", "tracker_update_ms", "jpeg_encode_ms", "dashboard_pipe_ms")}
            means["capture_read_ms"] = summary["capture_read_ms"]["mean"]
            means["http_write_ms"] = app.session.snapshot()["httpWriteMs"]["mean"]
            assert all(value is not None for value in means.values())
            print("Loopback mean ms", means, "processed", summary["frames_processed"],
                  "received", summary["frames_received"], "FPS", summary["throughput_fps"])
            # A bound, non-listening loopback port reliably rejects the next connection.
            with socket.socket() as unavailable:
                unavailable.bind(("127.0.0.1", 0))
                failed_url = f"rtsp://127.0.0.1:{unavailable.getsockname()[1]}/offline"
                post("connect", {"source": failed_url})
                with app.session.changed:
                    assert app.session.changed.wait_for(lambda: app.session.worker is None, timeout=60)
                failed = app.session.snapshot()
                assert failed["state"] == "Error" and failed["tracks"] == []
                assert "Camera connection failed" in failed["message"]
                assert failed_url not in json.dumps(failed)
        finally:
            app.shutdown()
            camera.shutdown()
