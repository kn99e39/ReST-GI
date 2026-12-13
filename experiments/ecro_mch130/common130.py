"""WL130 shared driver utilities (paths, protocol, logging); WL128 modules are imported unchanged from ../ecro_opt128.

Development mode (non-evidence): MCH130_DEV=1 reads MCH130_PROTOCOL and writes under results/mch130/dev/<MCH130_DEVTAG>; it uses the
development lights (seed 1280001) only.
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / 'ecro_opt128'))
os.environ.setdefault('OPT128_GPU_MEM_FRACTION', os.environ.get('MCH130_GPU_MEM_FRACTION', '0.85'))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import common128 as CM8  # noqa: E402  (sets the torch memory cap)

DEV_MODE = os.environ.get('MCH130_DEV') == '1'
PROTOCOL = Path(os.environ['MCH130_PROTOCOL']) if DEV_MODE else HERE / 'protocol' / 'protocol130.json'
OUT = REPO / 'results' / 'mch130' / (('dev/' + os.environ.get('MCH130_DEVTAG', 'pipeline')) if DEV_MODE else '')
OPT128 = REPO / 'results' / 'opt128'
CONTROL = REPO / 'results' / 'mch130' / 'control.json'

jd = CM8.jd
Log = CM8.Log
sha_file = CM8.sha_file


def protocol():
    return json.loads(PROTOCOL.read_text(encoding='utf8'))


def git_head():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    except Exception:
        return None


def env():
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'head': git_head(),
            'protocol_sha256': sha_file(PROTOCOL) if PROTOCOL.exists() else None, 'dev_mode': DEV_MODE,
            'modules_sha256': {p.name: sha_file(p) for p in sorted(HERE.glob('*.py'))}}


def throttle():
    """Optional GPU duty cap (control file {'duty': 0..1}); sleeps proportionally after a unit of work. Default: no cap."""
    try:
        d = float(json.loads(CONTROL.read_text()).get('duty', 1.0))
    except Exception:
        return
    if d < 1.0:
        torch.cuda.synchronize()
        time.sleep(0.25 * (1 - d) / max(d, 0.05))


def sha_obj(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]
