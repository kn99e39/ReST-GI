"""Bistro FBX inspection in Blender (background mode, CPU, read-only: nothing is saved back).
  blender -b --factory-startup --python inspect_bistro_blender.py -- <extracted_dir> <out_json>
Per FBX: objects by type, mesh objects, triangles (loop triangles), materials, image textures (resolved / missing on disk), lights,
cameras, animation data (actions / f-curves), bounding box, import time. Also records the Falcor .pyscene text summary.
"""
import json, re, sys, time
from pathlib import Path
import bpy

args = sys.argv[sys.argv.index('--') + 1:]
src, outp = Path(args[0]), Path(args[1])
res = {'blender': bpy.app.version_string, 'fbx': {}, 'pyscene': {}}
for fbx in sorted(src.glob('*.fbx')):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    t0 = time.perf_counter()
    try:
        bpy.ops.import_scene.fbx(filepath=str(fbx))
    except Exception as e:  # noqa: BLE001
        res['fbx'][fbx.name] = {'ok': False, 'error': repr(e)[:400]}; continue
    dt = time.perf_counter() - t0
    types = {}
    for o in bpy.data.objects:
        types[o.type] = types.get(o.type, 0) + 1
    tri = 0; lo = [1e30] * 3; hi = [-1e30] * 3
    for o in bpy.data.objects:
        if o.type == 'MESH':
            m = o.data; m.calc_loop_triangles(); tri += len(m.loop_triangles)
            for c in o.bound_box:
                w = o.matrix_world @ __import__('mathutils').Vector(c)
                lo = [min(a, b) for a, b in zip(lo, w)]; hi = [max(a, b) for a, b in zip(hi, w)]
    imgs = [i for i in bpy.data.images if i.source == 'FILE']
    missing = [i.filepath for i in imgs if not Path(bpy.path.abspath(i.filepath)).exists()]
    acts = [a.name for a in bpy.data.actions]
    res['fbx'][fbx.name] = {'ok': True, 'import_s': round(dt, 1), 'objects_by_type': types, 'mesh_datablocks': len(bpy.data.meshes),
                            'triangles': tri, 'materials': len(bpy.data.materials), 'image_textures': len(imgs), 'missing_images': len(missing),
                            'missing_examples': missing[:10], 'lights': [(l.name, l.type) for l in bpy.data.lights], 'cameras': [c.name for c in bpy.data.cameras],
                            'actions': acts[:20], 'action_count': len(acts), 'bbox_min': lo, 'bbox_max': hi, 'file_bytes': fbx.stat().st_size}
    print('FBX', fbx.name, json.dumps({k: res['fbx'][fbx.name][k] for k in ('import_s', 'triangles', 'materials', 'image_textures', 'missing_images', 'action_count')}), flush=True)
for p in sorted(src.glob('*.pyscene')):
    t = p.read_text(errors='replace')
    res['pyscene'][p.name] = {'lines': len(t.splitlines()), 'imports': re.findall(r"importScene\(([^)]*)\)", t),
                              'lights': re.findall(r"(\w+Light)\(", t), 'cameras': len(re.findall(r'Camera\(', t)), 'env_map': re.findall(r"EnvMap[^\n]*", t)[:3],
                              'animations': len(re.findall(r'Animation\(', t)), 'text_head': t[:1500]}
outp.write_text(json.dumps(res, indent=1))
print('BISTRO_DONE', flush=True)
