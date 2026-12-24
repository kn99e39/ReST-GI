"""HTTP front of the playground (standard library only). It never touches the backend: handlers post commands to the
engine's inbox and wait for packed frames.

  GET  /                     the viewport page (web/index.html and its two scripts)
  GET  /info                 scene description, settings, presets
  GET  /status               what the worker is doing now (also while a state build blocks frames)
  GET  /frame?after=N        long poll: the newest frame with index > N (engine.pack_frame), or 204 after the timeout;
                             with &enc=f2 the image is float16 (engine.half_frame) and gzipped when the client takes it
  POST /cmd                  one JSON command: {"type": "scene" | "camera" | "settings" | "action", ...}

The server binds to the loopback interface by default and refuses requests that name another host or origin than the
loopback names, the bound address and the names passed as `names` (the tailnet names of --tailnet).
"""

import gzip
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .engine import half_frame

WEB = Path(__file__).resolve().parent / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/math.js": ("math.js", "text/javascript; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8")}
COMMANDS = {"scene", "camera", "settings", "action"}
MAX_BODY = 1 << 20


def make_handler(engine, allowed_hosts):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True          # header and body are two writes

        def log_message(self, *args):
            pass

        def _send(self, code, body=b"", ctype="application/json", encoding=None):
            self.send_response(code)
            if encoding:
                self.send_header("Content-Encoding", encoding)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, default=str).encode("utf8"))

        def _local(self):
            origin = self.headers.get("Origin")
            try:
                if urlparse("//" + (self.headers.get("Host") or "")).hostname not in allowed_hosts:
                    return False
                return origin is None or urlparse(origin).hostname in allowed_hosts
            except ValueError:                  # not a host name at all
                return False

        def do_GET(self):
            if not self._local():
                return self._send(403)
            u = urlparse(self.path)
            try:
                if u.path in STATIC:
                    name, ctype = STATIC[u.path]
                    return self._send(200, (WEB / name).read_bytes(), ctype)
                if u.path == "/info":
                    return self._json(engine.info())
                if u.path == "/status":
                    return self._json(dict(engine.status, frame=engine.frames.index))
                if u.path == "/frame":
                    q = parse_qs(u.query)
                    after = int(q.get("after", ["0"])[0])
                    timeout = max(0.0, min(float(q.get("timeout", ["10"])[0]), 25.0))
                    _, data = engine.frames.wait(after, timeout)
                    if data is None:
                        return self._send(204)
                    if q.get("enc", [""])[0] == "f2":
                        data = half_frame(data)
                        if "gzip" in (self.headers.get("Accept-Encoding") or ""):
                            return self._send(200, gzip.compress(data, 1), "application/octet-stream", "gzip")
                    return self._send(200, data, "application/octet-stream")
                return self._send(404)
            except (BrokenPipeError, ConnectionError):
                pass
            except ValueError as e:
                self._json(dict(ok=False, error=str(e)), 400)

        def do_POST(self):
            if not self._local():
                return self._send(403)
            if urlparse(self.path).path != "/cmd":
                return self._send(404)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= MAX_BODY:
                    return self._json(dict(ok=False, error="bad length"), 400)
                cmd = json.loads(self.rfile.read(n).decode("utf8"))
                if not isinstance(cmd, dict) or cmd.get("type") not in COMMANDS:
                    return self._json(dict(ok=False, error="unknown command"), 400)
                engine.post(cmd)
                self._json(dict(ok=True))
            except (BrokenPipeError, ConnectionError):
                pass
            except ValueError as e:
                self._json(dict(ok=False, error=str(e)), 400)

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"       # on Windows it lets two playgrounds share one port


def serve(engine, host="127.0.0.1", port=8139, names=()):
    """Starts the server on a daemon thread and returns it. names: further host names a request may carry."""
    allowed = {"127.0.0.1", "localhost", "::1", host.lower(), *(n.lower() for n in names)}
    httpd = Server((host, port), make_handler(engine, allowed))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, name="playground-http", daemon=True).start()
    return httpd
