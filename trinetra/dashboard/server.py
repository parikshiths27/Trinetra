"""Loopback-only HTTP interface. Only explicitly listed assets and fields are served."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sqlite3
import time
from pathlib import Path
from urllib.parse import urlsplit

from trinetra.dashboard.session import Session

ASSETS = Path(__file__).with_name("web")
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/monitor.css": ("monitor.css", "text/css; charset=utf-8"),
          "/fences.js": ("fences.js", "text/javascript; charset=utf-8"),
          "/monitor.js": ("monitor.js", "text/javascript; charset=utf-8")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        super().end_headers()

    def local_request(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.reply(403, {"error": "Loopback access required."})
            return False
        return True

    def reply(self, status, content, mime="application/json"):
        data = content if isinstance(content, bytes) else json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.local_request():
            return
        path = urlsplit(self.path)
        if path.path in STATIC:
            name, mime = STATIC[path.path]
            self.reply(200, (ASSETS / name).read_bytes(), mime)
        elif path.path == "/api/status":
            self.reply(200, self.server.session.snapshot())
        elif path.path == "/api/stream":
            session = self.server.session
            snapshot = session.snapshot()
            if snapshot["state"] != "Live" or path.query != snapshot["session"]:
                self.reply(409, {"error": "No live frames for this session."})
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=trinetra")
            self.end_headers()
            self.connection.settimeout(5)
            sequence = 0
            try:
                while item := session.next_frame(path.query, sequence):
                    sequence, jpeg = item
                    if jpeg:
                        started = time.perf_counter()
                        self.wfile.write(b"--trinetra\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                        elapsed = (time.perf_counter() - started) * 1000
                        with session.changed:
                            if session.directory and session.directory.name == path.query:
                                session.http_writes += 1
                                session.http_write_ms += elapsed
                self.wfile.write(b"--trinetra--\r\n")
            except OSError:
                pass
        else:
            self.reply(404, {"error": "Unknown path."})

    def do_POST(self):
        if not self.local_request():
            return
        if (self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get_content_type() != "application/json"):
            self.reply(403, {"error": "Use the local dashboard to control the camera."})
            return
        if self.path not in ("/api/connect", "/api/disconnect", "/api/fences"):
            self.reply(404, {"error": "Unknown path."})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= (16384 if self.path == "/api/fences" else 4096):
                raise ValueError("Invalid request size.")
            try:
                body = json.loads(self.rfile.read(size))
            except (ValueError, UnicodeError):
                raise ValueError("Invalid JSON.") from None
            if self.path == "/api/connect":
                self.server.session.connect(body)
            elif self.path == "/api/fences":
                self.server.session.update_fence(body)
            else:
                self.server.session.disconnect()
        except ValueError as error:
            self.reply(400, {"error": str(error)})
        except RuntimeError as error:
            self.reply(409, {"error": str(error)})
        except sqlite3.Error:
            self.reply(503, {"error": "Local fence library unavailable."})
        except OSError:
            self.reply(503, {"error": "Cannot start or stop the local worker. Check the output directory and runtime."})
        else:
            self.reply(202, self.server.session.snapshot())


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, port, config):
        self.session = Session(config)
        super().__init__(("127.0.0.1", port), Handler)

    def server_close(self):
        self.session.disconnect(wait=True)
        super().server_close()
