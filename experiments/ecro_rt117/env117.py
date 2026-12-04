"""WL117 runtime environment bootstrap: selects the Mitsuba / Dr.Jit build BEFORE anything imports mitsuba.

RT117_MI_DIR      a --target install of Mitsuba >= 3.7 / Dr.Jit >= 1.1 (dr.freeze). Defaults: LabServer69 ~/rest_dyn101/external/mi_3.8.0
                  (WL101 stack, Mitsuba 3.8.0 / Dr.Jit 1.3.1); local PC external/mi39_dyn101 (Mitsuba 3.9.1 / Dr.Jit 1.5.0).
RT117_MI_SYSTEM=1 use the interpreter's own mitsuba (reference stack, e.g. the TransGI venv Mitsuba 3.6.4 / Dr.Jit 1.0.5 for B1-orig).
RT117_FREEZE=0    run every Dr.Jit program eagerly (attribution control).
Shims for the unchanged frozen sources (WL101 rt101 precedent): dr.eq / dr.neq; load_dict(optimize=False) only for the scene86 family
(the LR3 XML is loaded by load_file with the default optimisation, exactly as pt114a / eval114a did on 3.6.4).
"""
import os, sys, platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent


def _default_mi_dir():
    for c in (Path.home() / 'rest_dyn101' / 'external' / 'mi_3.8.0', REPO / 'external' / 'mi39_dyn101'):
        if c.exists():
            return c
    return None


SYSTEM = os.environ.get('RT117_MI_SYSTEM') == '1'
MI_DIR = None if SYSTEM else Path(os.environ.get('RT117_MI_DIR') or _default_mi_dir())
if MI_DIR is not None:
    sys.path.insert(0, str(MI_DIR))
import mitsuba as mi  # noqa: E402
mi.set_variant('cuda_ad_rgb')
import drjit as dr  # noqa: E402

HAS_FREEZE = hasattr(dr, 'freeze')
FREEZE = os.environ.get('RT117_FREEZE', '1') == '1' and HAS_FREEZE
if not hasattr(dr, 'eq'):
    dr.eq = lambda a, b: a == b
    dr.neq = lambda a, b: a != b
F, U, I32, U64 = mi.Float, mi.UInt32, mi.Int32, mi.UInt64


def maybe_freeze(fn):
    return dr.freeze(fn) if FREEZE else fn


def scene86_load_dict_shim():
    """Mitsuba >= 3.6 merges same-BSDF meshes in load_dict; the scene86 family needs the 3.5.1 shapes / ids (rt101:37)."""
    _ld = mi.load_dict
    if getattr(_ld, '_rt117', False):
        return
    if 'optimize' in (_ld.__doc__ or ''):
        f = lambda d, **kw: _ld(d, optimize=False, **kw)
        f._rt117 = True
        mi.load_dict = f


def versions():
    import torch, numpy
    v = {'mitsuba': mi.__version__, 'drjit': dr.__version__, 'freeze': FREEZE, 'mi_dir': str(MI_DIR) if MI_DIR else 'system',
         'torch': torch.__version__, 'cuda_torch': torch.version.cuda, 'numpy': numpy.__version__, 'python': platform.python_version(),
         'host': platform.node()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        v.update(gpu=p.name, vram_gib=round(p.total_memory / 2 ** 30, 2), cc=f'{p.major}.{p.minor}',
                 tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
    try:
        import subprocess
        q = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,utilization.gpu,memory.used', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        v['nvidia_smi'] = q
    except Exception as e:                                   # noqa: BLE001
        v['nvidia_smi'] = f'unavailable: {e}'
    return v


def sync():
    import torch
    dr.sync_thread(); torch.cuda.synchronize()


def t2d(t, typ=None):
    """torch (cuda, contiguous) -> Dr.Jit array sharing memory (DLPack, no copy)."""
    return (typ or F)(t.contiguous().__dlpack__())
