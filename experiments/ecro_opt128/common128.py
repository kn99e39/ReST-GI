"""WL128 shared driver utilities: protocol loading, JSON output, logging, GPU throttle control file."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

# Keep torch's cached pool below the physical VRAM: on Windows (WDDM) an over-subscribed device spills into shared system
# memory and runs 10-50x slower instead of failing; with a cap the caching allocator frees cached blocks and retries first.
# Leaves room for the Mitsuba / Dr.Jit reference renders in the same process. Does not change any computed value.
GPU_MEM_FRACTION = float(os.environ.get('OPT128_GPU_MEM_FRACTION', '0.85'))
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(GPU_MEM_FRACTION)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
# development mode (non-evidence): OPT128_DEV=1 reads OPT128_PROTOCOL and writes under results/opt128/dev/pipeline, with development
# lights / beams only (no primary source configuration is evaluated)
DEV_MODE = os.environ.get('OPT128_DEV') == '1'
PROTOCOL = Path(os.environ['OPT128_PROTOCOL']) if DEV_MODE else HERE / 'protocol' / 'protocol128.json'
OUT = REPO / 'results' / 'opt128' / (('dev/' + os.environ.get('OPT128_DEVTAG', 'pipeline')) if DEV_MODE else '')
CONTROL = REPO / 'results' / 'opt128' / 'control.json'


def protocol():
    return json.loads(PROTOCOL.read_text(encoding='utf8'))


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jd(x, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, indent=1, default=_conv), encoding='utf8')


def _conv(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.detach().cpu().numpy().tolist()
    raise TypeError(type(o))


def git_head():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    except Exception:
        return None


def env():
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'head': git_head(),
            'protocol_sha256': sha_file(PROTOCOL) if PROTOCOL.exists() else None, 'dev_mode': DEV_MODE}


class Log:
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a):
        msg = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
        print(msg, flush=True)
        with open(self.path, 'a', encoding='utf8') as f:
            f.write(msg + '\n')


def throttle():
    """Optional GPU duty cap (control file {'duty': 0..1}); sleeps proportionally after a unit of work. Default: no cap."""
    try:
        c = json.loads(CONTROL.read_text())
        d = float(c.get('duty', 1.0))
    except Exception:
        return
    if d < 1.0:
        torch.cuda.synchronize()
        time.sleep(0.25 * (1 - d) / max(d, 0.05))
