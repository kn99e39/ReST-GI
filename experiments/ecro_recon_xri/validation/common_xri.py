"""XRI validation helpers (record XRI; frozen protocol ../protocol/xri_validation.json). stdlib + numpy at import; no GPU work.

Every validation script writes ONLY below XRI_OUT (a fresh folder per run; existing results are never overwritten) and refuses
historical evidence roots (the WL117 / WL116A Main-host result folders and any ReST-GI checkout).
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
EXP = PKG.parent
REPO = EXP.parent
for _d in (EXP / "ecro_rep117", PKG):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
PROTOCOL = PKG / "protocol" / "xri_validation.json"
FAMILY = 1_190_000_000                 # XRI seed family (WL113-WL117 used 1_17x_xxx_xxx and 1_18x_xxx_xxx)
FORBIDDEN = ("\\rep117\\repo\\results", "\\rep116a\\repo\\results", "\\rep116\\repo\\results", "\\rep115\\repo\\results",
             "\\rep114\\repo\\results", "\\projects\\rest-gi\\", "\\restgi_artifacts\\")


def seed(i0, i1, i2):
    assert 0 <= i0 < 10 and 0 <= i1 < 100 and 0 <= i2 < 1000, (i0, i1, i2)
    return FAMILY + i0 * 100_000 + i1 * 1_000 + i2


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def out_root():
    o = os.environ.get("XRI_OUT")
    if not o:
        raise SystemExit("XRI_OUT is not set: validation outputs go to an explicit fresh folder")
    p = Path(o).resolve()
    low = str(p).lower().replace("/", "\\") + "\\"
    if any(b in low for b in FORBIDDEN):
        raise SystemExit(f"refusing to write validation output under {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    return path


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def blob_sha1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def to64(x):
    if hasattr(x, "detach"):
        return x.detach().double().cpu().numpy()
    return np.asarray(x, np.float64)


def stat(a, b):
    """bitwise, max |d|, rel L1, per-component mean rel (axis 0 = components when ndim >= 2)."""
    a, b = to64(a), to64(b)
    d = np.abs(a - b)
    sb = float(np.abs(b).sum())
    out = {"bitwise": bool(np.array_equal(a, b)), "max_abs": float(d.max()) if d.size else 0.0,
           "rel_l1": float(d.sum() / sb) if sb > 0 else (0.0 if (not d.size or float(d.max()) == 0.0) else float("inf"))}
    if a.ndim >= 2:
        cm = [abs(float(a[i].mean()) / float(b[i].mean()) - 1.0) if float(b[i].mean()) != 0 else abs(float(a[i].mean()))
              for i in range(a.shape[0])]
        out["component_mean_rel_max"] = float(max(cm))
    return out


def gflat(g, pre="", out=None):
    """guide dict -> {name: numpy} (descriptor fields under x_*)."""
    out = {} if out is None else out
    for k, v in g.items():
        if isinstance(v, dict):
            gflat(v, pre + "x_", out)
        else:
            out[pre + k] = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    return out


def g_equal(g1, g2):
    a, b = gflat(g1), gflat(g2)
    return bool(set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a))


def smi():
    q = "utilization.gpu,memory.used,power.draw,pstate,clocks.sm,temperature.gpu"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return dict(zip(q.split(","), [x.strip() for x in r.stdout.strip().split(",")]))
    except Exception as e:                                  # noqa: BLE001
        return {"error": str(e)}


def provenance(root=REPO):
    """loaded modules under the repository root: relative path and git blob sha1 of the LF-normalized bytes."""
    rr = str(Path(root).resolve()).lower()
    out = {}
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f or not Path(f).is_absolute():          # e.g. torch._classes carries a bare relative '_classes.py'
            continue
        p = Path(f).resolve()
        if str(p).lower().startswith(rr) and p.suffix == ".py" and p.is_file():
            out[name] = {"rel": str(p.relative_to(Path(root).resolve())).replace("\\", "/"),
                         "blob_sha1": blob_sha1(p.read_bytes().replace(b"\r\n", b"\n"))}
    outside = sorted(n for n, m in sys.modules.items() if getattr(m, "__file__", None) and "ecro" in str(m.__file__).lower()
                     and not str(Path(m.__file__).resolve()).lower().startswith(rr))
    return {"modules": out, "ecro_modules_outside_root": outside}


def environment():
    env = {k: os.environ.get(k) for k in ("RT117_MI_DIR", "DYN101_MI_DIR", "DYN101_MI_VERSION", "RT117_REP_STACK", "WL117_LR3_XML",
                                          "RESTGI_RECON_STORE", "REP114_OUT", "REP115_OUT", "REP116_OUT", "REP116A_OUT",
                                          "REP117_OUT", "XRI_OUT")}
    v = {"python": sys.version.split()[0], "platform": platform.platform(), "host": platform.node()}
    for mod in ("torch", "triton", "mitsuba", "drjit", "numpy"):
        m = sys.modules.get(mod)
        if m is not None:
            v[mod] = getattr(m, "__version__", None)
            if mod in ("mitsuba", "drjit"):
                v[mod + "_file"] = getattr(m, "__file__", None)
    t = sys.modules.get("torch")
    if t is not None and t.cuda.is_available():
        v["gpu"] = t.cuda.get_device_name(0)
        v["cuda"] = t.version.cuda
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        v["driver"] = r.stdout.strip()
    except Exception as e:                                  # noqa: BLE001
        v["driver"] = f"error {e}"
    return {"env": env, "versions": v, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def ok_all(d):
    """True when every leaf named 'ok' / 'pass' (and every boolean check) in a nested result dict is True."""
    if isinstance(d, dict):
        return all(ok_all(v) for k, v in d.items() if k not in ("info", "reported"))
    if isinstance(d, list):
        return all(ok_all(v) for v in d)
    if isinstance(d, bool):
        return d
    return True
