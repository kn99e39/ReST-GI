"""WL130B (Historical Transport Information Loss Regression) shared definitions: paths, workloads, seeds, environment.

Workloads (fixed before any WL130B evidence and before any historical per-workload error was read, by a geometry-only rule): per
scene, the two historical WL123A held-out workloads (ecro_oi123a/protocol/planA.json) of the loss ROI's view with the most 8 x 8 blocks
entirely inside the loss ROI (camera masks of the preserved WL123A Stage B camera pass; ties -> plan order). Reason: the historical
debiased block metric needs >= 20 full blocks (analyzeD_b MIN_FULL) and its bootstrap SE an n_eff >= 20; the plan-order lens
workloads L129 (81 ROI pixels, 0 full blocks) and L130 (20) would leave the lens comparison without support.
  sphere  S128, S129  view ZC    (every S workload has 2668 ROI pixels / 24 full blocks -> plan order; smooth glass sphere S of WL119A;
                                  loss ROI floor_caustic)
  lens    L132, L155  view VTLL  (34299 / 32592 ROI pixels, 479 / 462 full blocks; the next are L141 108, L136 49; WL119B lens LZ with
                                  the same C2 lights; loss ROI through_focal)
Historical inputs (read only): the WL123A run root in the d01 worktree (wl119a/ configurations, lens_cache/ PLY, B/prB_*.npz).
They are copied (sha256 recorded) into OUT/root before use; nothing under the historical root is written.
"""
import hashlib, json, os, platform, subprocess, sys, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEV_MODE = os.environ.get('HIST130B_DEV') == '1'
OUT = REPO / 'results' / 'hist130b' / (('dev/' + os.environ.get('HIST130B_DEVTAG', 'pipeline')) if DEV_MODE else 'primary')
HIST_ROOT = REPO / '.claude' / 'worktrees' / 'd01' / 'results' / 'oi123a' / 'primary'
ROOT = OUT.parent / 'root' if not DEV_MODE else OUT / 'root'
PROTOCOL = HERE / 'protocol' / 'protocol130b.json'

WORKLOADS = {'S128': 'ZC', 'S129': 'ZC', 'L132': 'VTLL', 'L155': 'VTLL'}
SCENES = {'sphere': ['S128', 'S129'], 'lens': ['L132', 'L155']}
LOSS_ROI = {'sphere': 'floor_caustic', 'lens': 'through_focal'}
DEV_WORKLOADS = {'S1': 'ZC', 'L1': 'VTLL'}       # development only (training lights; never evidence)
RES = 256
SPP_CAM = 64                                     # camera spp per camera seed (historical Stage B)
K_PROBE = 4                                      # probes per read (historical)
N_SEEDS = 2                                      # camera seeds 0 / 1 (the historical debiased metric pairs them)


def scene_of(wl):
    return 'sphere' if wl[0] == 'S' else 'lens'


def workloads():
    return DEV_WORKLOADS if DEV_MODE else WORKLOADS


def scenes():
    return {'sphere': ['S1'], 'lens': ['L1']} if DEV_MODE else SCENES


def seed_of(kind, key, k=0):
    """1302000000 + base * 1e6 + (crc32(key) % 997) * 1000 + k; bases cam 1, probe 2, qref 3, maps 4, room 5, readout 6, test 7
    (new: no historical stream reused). $HIST130B_DEV prefixes the key in development passes."""
    base = {'cam': 1, 'probe': 2, 'qref': 3, 'maps': 4, 'room': 5, 'readout': 6, 'test': 7}[kind]
    key = ('DEV:' if DEV_MODE else '') + key
    return 1302000000 + base * 1000000 + (zlib.crc32(key.encode()) % 997) * 1000 + int(k)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def git_head():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    except Exception:
        return None


def env():
    e = {'python': sys.version.split()[0], 'platform': platform.platform(), 'git_head': git_head(), 'dev_mode': DEV_MODE,
         'modules130b_sha256': {p.name: sha_text(p) for p in sorted(HERE.glob('*.py'))},
         'protocol130b_sha256': sha_text(PROTOCOL) if PROTOCOL.exists() else None}
    try:
        import torch
        e['torch'] = torch.__version__
        e['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    try:
        import mitsuba as mi
        e['mitsuba'] = mi.__version__
    except Exception:
        pass
    return e


def _jdefault(x):
    import numpy as np
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def jd(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_jdefault), encoding='utf8', newline='\n')
    os.replace(tmp, p)


def savez(fn, **kw):
    import numpy as np
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = fn.with_name(fn.stem + '.tmp.npz')
    np.savez(tmp, **kw)
    os.replace(tmp, fn)


class Log:
    def __init__(self, p):
        self.p = Path(p); self.p.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a):
        import time
        s = time.strftime('%Y-%m-%dT%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        with open(self.p, 'a', encoding='utf8') as fh:
            fh.write(s + '\n')


def prepare_root():
    """Copy the historical configuration and lens-cache inputs into ROOT (sha256 manifest); idempotent."""
    import shutil
    man = {}
    for rel in ['wl119a/cfg_C2_S.json'] + [str(p.relative_to(HIST_ROOT)).replace('\\', '/') for p in sorted((HIST_ROOT / 'lens_cache').rglob('*')) if p.is_file()]:
        src = HIST_ROOT / rel; dst = ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        h = sha_file(dst)
        assert h == sha_file(src), rel
        man[rel] = h
    jd({'source': str(HIST_ROOT.relative_to(REPO)), 'files': man}, ROOT / 'manifest.json')
    return man
