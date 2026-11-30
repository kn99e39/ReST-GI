"""Bistro embedded-animation inspection in Blender (background, read-only). Per FBX and action: animated object, object type, frame
range, scene fps, f-curve channels, keyframe counts and value spans (does the channel actually change?). Camera intrinsics per FBX.
  blender -b --factory-startup --python inspect_bistro_anim_blender.py -- <extracted_dir> <out_json>
"""
import json, sys
from pathlib import Path
import bpy

args = sys.argv[sys.argv.index('--') + 1:]
src, outp = Path(args[0]), Path(args[1])
res = {}
for fbx in sorted(src.glob('*.fbx')):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    sc = bpy.context.scene
    r = {'scene_frame_range': [sc.frame_start, sc.frame_end], 'fps': sc.render.fps / sc.render.fps_base, 'actions': []}
    users = {}
    for o in bpy.data.objects:
        if o.animation_data and o.animation_data.action:
            users.setdefault(o.animation_data.action.name, []).append((o.name, o.type))
    for a in bpy.data.actions:
        ch = {}
        for fc in getattr(a, 'fcurves', []):
            v = [k.co[1] for k in fc.keyframe_points]
            ch[f'{fc.data_path}[{fc.array_index}]'] = {'keys': len(v), 'span': (max(v) - min(v)) if v else 0.0}
        moving = sorted(k for k, x in ch.items() if x['span'] > 1e-6)
        r['actions'].append({'action': a.name, 'objects': users.get(a.name, []), 'frame_range': list(a.frame_range), 'channels': len(ch),
                             'changing_channels': moving, 'max_keys': max([x['keys'] for x in ch.values()] or [0])})
    cams = []
    for o in bpy.data.objects:
        if o.type == 'CAMERA':
            c = o.data
            cams.append({'name': o.name, 'lens_mm': c.lens, 'sensor_width_mm': c.sensor_width, 'angle_deg': c.angle * 57.29578, 'clip': [c.clip_start, c.clip_end],
                         'location_frame_start': list(o.matrix_world.translation)})
    r['cameras'] = cams
    res[fbx.name] = r
    print('ANIM', fbx.name, len(r['actions']), r['scene_frame_range'], r['fps'], flush=True)
outp.write_text(json.dumps(res, indent=1))
print('ANIM_DONE', flush=True)
