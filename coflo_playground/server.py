"""HTTP front of the playground (standard library only). It never touches the backend: handlers post commands to the
engine's inbox and wait for packed frames.

  GET  /                     the viewport page (web/index.html and its two scripts)
  GET  /info                 scene description, settings, presets
  GET  /status               what the worker is doing now (also while a state build blocks frames)
  GET  /frame?after=N        long poll: the newest frame with index > N (engine.pack_frame), or 204 after the timeout
  POST /cmd                  one JSON command: {"type": "scene" | "camera" | "settings" | "action", ...}

The server binds to the loopback interface by default and refuses requests that name another host or origin.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).resolve().parent / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/math.js": ("math.js", "text/javascript; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8")}
COMMANDS = {"scene", "camera", "settings", "action"}
MAX_BODY = 1 << 20


def make_handler(engine, allowed_hosts):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code, body=b"", ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, default=str).encode("utf8"))

        def _local(self):
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            origin = self.headers.get("Origin")
            if host not in allowed_hosts:
                return False
            return origin is None or urlparse(origin).hostname in allowed_hosts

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


def serve(engine, host="127.0.0.1", port=8139):
    """Starts the server on a daemon thread and returns it."""
    allowed = {"127.0.0.1", "localhost", "::1", host}
    httpd = ThreadingHTTPServer((host, port), make_handler(engine, allowed))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, name="playground-http", daemon=True).start()
    return httpd
