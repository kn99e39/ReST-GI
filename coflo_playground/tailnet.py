"""Publishing the viewport inside the user's tailnet (python -m coflo_playground --tailnet).

The playground keeps listening on the loopback interface only. `tailscale serve` on this machine takes the requests of
the tailnet and passes them on, so no firewall rule and no public port is needed. Plain HTTP inside the tailnet: the
connection between the machines is encrypted by Tailscale itself."""

import json
import shutil
import subprocess
from pathlib import Path

WINDOWS_CLI = Path(r"C:\Program Files\Tailscale\tailscale.exe")


def _cli():
    exe = shutil.which("tailscale") or (str(WINDOWS_CLI) if WINDOWS_CLI.exists() else None)
    if exe is None:
        raise RuntimeError("the tailscale command was not found")
    return exe


def _run(*args, timeout=20):
    try:
        r = subprocess.run([_cli(), *args], capture_output=True, text=True, encoding="utf8", errors="replace",
                           stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired as e:      # the command waits when the tailnet still has to allow `serve`
        raise RuntimeError(f"tailscale {args[0]} did not answer in {timeout} s: {e.stdout or ''}") from None
    if r.returncode:
        raise RuntimeError(f"tailscale {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout


def host_names():
    """The names of this machine in the tailnet: [full name, short name]."""
    s = json.loads(_run("status", "--json"))
    name = (s.get("Self") or {}).get("DNSName", "").rstrip(".").lower()
    if s.get("BackendState") != "Running" or not name:
        raise RuntimeError("Tailscale is not connected on this machine")
    return [name, name.split(".")[0]]


def _targets(config, port):
    """What `tailscale serve` already does on this port: a list of proxy targets, or None when the port is free."""
    if str(port) not in (config.get("TCP") or {}):
        return None
    return [h.get("Proxy") for hp, web in (config.get("Web") or {}).items() if hp.endswith(f":{port}")
            for h in (web.get("Handlers") or {}).values()]


def publish(port):
    """Makes http://127.0.0.1:port reachable as http://<this machine>:port in the tailnet; returns the URL."""
    target = f"http://127.0.0.1:{port}"
    held = _targets(json.loads(_run("serve", "status", "--json") or "{}"), port)
    if held is not None and held != [target]:       # an entry of an earlier playground run is taken over
        raise RuntimeError(f"tailscale serve already uses port {port} for something else; choose another --port")
    _run("serve", "--bg", f"--http={port}", target)
    return f"http://{host_names()[0]}:{port}/"


def unpublish(port):
    _run("serve", f"--http={port}", "off")
