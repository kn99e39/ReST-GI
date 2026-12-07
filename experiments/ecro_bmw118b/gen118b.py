"""WL118B data generation: the unchanged WL114A generator (experiments/ecro_lr3_114a/gen114a.py, pt114a) on the BMW scene.

Execution differences only (no scientific change to the generator):
  - the WL117 runtime stack is selected first (env117: Mitsuba 3.9.1 / Dr.Jit 1.5.0 from external/mi39_dyn101);
  - scenes load with optimize=False, as the WL117 runtime does, so patch ids follow the XML shape order on Mitsuba >= 3.7;
  - pt114a.Ctx.trace_deep runs as one Dr.Jit symbolic loop (fast118b; bit-identical to the original on BMW data, verified
    2026-12-07: every bucket rel L1 0.0, equal counts). Set WL118B_ORIG_LOOP=1 for the original Python event loop.
    All 128 train items and val g000 were written with the original loop; the rest with the symbolic loop.

  rest_rt117_venv python gen118b.py SCENE_XML OUT_ROOT [split ...]      (WL114A_DEV=1: 3 items per split, spp / 16)
  rest_rt117_venv python gen118b.py --par SCENE_XML OUT_ROOT SPLIT [reverse]   (gen114a_par helper)
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_rt117'))
import env117  # noqa: E402,F401
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import pt114a  # noqa: E402

_load = pt114a.load_scene
pt114a.load_scene = lambda path, res=(640, 360), **kw: _load(path, res, **{'optimize': False, **kw})
import os  # noqa: E402
if os.environ.get('WL118B_ORIG_LOOP') != '1':
    sys.path.insert(0, str(HERE))
    import fast118b  # noqa: E402
    fast118b.install()

if __name__ == '__main__':
    if sys.argv[1] == '--par':
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        import runpy
        runpy.run_path(str(HERE.parent / 'ecro_lr3_114a' / 'gen114a_par.py'), run_name='__main__')
    else:
        import gen114a
        gen114a.main()
