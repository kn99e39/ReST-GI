"""WL118B scene probe: load the exported BMW scene on the WL117 runtime stack (Mitsuba 3.9.1, optimize=False), render a
native Mitsuba path-traced preview, and count the ECRO patches (mesh102 rule) per object.

  rest_rt117_venv python probe_scene118b.py SCENE_DIR OUT_DIR [spp]
"""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_rt117')); sys.path.insert(0, str(HERE.parent / 'ecro_lr3_102'))
import env117  # noqa: E402  (selects Mitsuba 3.9.1 before anything imports mitsuba)
import mitsuba as mi  # noqa: E402
import numpy as np  # noqa: E402
import mesh102  # noqa: E402

scene_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); spp = int(sys.argv[3]) if len(sys.argv) > 3 else 64
out.mkdir(parents=True, exist_ok=True)
t = time.time()
scene = mi.load_file(str(scene_dir / 'scene_bmw118b.xml'), resx=640, resy=360, optimize=False)
print('load', round(time.time() - t, 1), 's; shapes', len(scene.shapes()), 'emitters', len(scene.emitters()))
t = time.time()
img = mi.render(scene, spp=spp)
mi.util.write_bitmap(str(out / 'preview_path_mitsuba.exr'), img)
mi.util.write_bitmap(str(out / 'preview_path_mitsuba.png'), img)
print('render', spp, 'spp', round(time.time() - t, 1), 's; mean', float(np.asarray(img).mean()))

meshes = mesh102.mesh_arrays(scene, mi)
t = time.time()
try:
    g = mesh102.MeshGeom(meshes)
    objs, N = g.objects, g.N
except AssertionError as e:
    print('ASSERT', e)
    objs, N = [], 0
    for m in meshes:
        gi = mesh102.MeshGeom([m]); objs += gi.objects; N += gi.N
print('patches N =', N, 'build', round(time.time() - t, 1), 's')
agg = {}
for o in objs:
    k = o['id'].split('__')[0]
    agg[k] = agg.get(k, 0) + o['patches_per_side'] * o['sides']
for k, v in sorted(agg.items(), key=lambda x: -x[1])[:25]:
    print('  %-22s %6d' % (k, v))
json.dump(dict(N=N, per_object=objs), open(out / 'patches.json', 'w'), indent=1)
