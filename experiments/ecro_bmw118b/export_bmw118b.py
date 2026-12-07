"""WL118B: export the official BMW27 Blender scene to a Mitsuba 3 scene for the ECRO pipeline.

Run inside Blender (background, autoexec disabled):
  blender -b --disable-autoexec --factory-startup bmw27_gpu.blend --python export_bmw118b.py -- OUT_DIR [--floor-crop X0 X1 Y0 Y1]

Contract (ECRO LR3 precedent, docs/worklogs/118B_*):
  - the floor (52 m cyclorama) is replaced by its flat part inside --floor-crop, one-sided; the emitter panel is one-sided
    and faces down (patch budget N < 32768);
  - every shape is a triangle mesh (binary PLY, world space, Y-up: Mitsuba (x, y, z) = Blender (x, z, -y));
  - one PLY per (object instance, material slot); shape order is the sorted shape-id order;
  - Cycles materials are mapped to Mitsuba BSDFs that the ECRO encoder understands (diffuse, roughplastic,
    isotropic roughconductor); every opaque BSDF is wrapped in twosided;
  - glass is kept (owner decision 2026-12-07) as Mitsuba dielectric BSDFs; ECRO itself has no refractive boundary;
  - lighting (owner allowed changes): only the overhead 'Light' panel is an area emitter; the world background and
    the headlight emitters are not emitters;
  - film resolution is $resx / $resy; the first sensor is the scene camera 'Camera'.
"""
import bpy, bmesh, json, math, os, struct, sys
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = argv[0]
CROP = None
if '--floor-crop' in argv:
    i = argv.index('--floor-crop'); CROP = [float(x) for x in argv[i + 1:i + 5]]
os.makedirs(os.path.join(OUT, 'meshes'), exist_ok=True)


def b2m(p):
    """Blender Z-up -> Mitsuba Y-up."""
    return (p[0], p[2], -p[1])


def r2(r):
    return max(float(r) ** 2, 1e-3)


def col(c):
    return [round(float(x), 5) for x in c[:3]]


def tex_mean(path):
    img = bpy.data.images.load(bpy.path.abspath(path), check_existing=True)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, img.channels)[:, :3]
    return [round(float(x), 5) for x in px.mean(0)]   # Blender pixels are linear for sRGB images


# ------------------------------------------------------------------ material map (Cycles node values, see worklog)
def tx(rel):
    return tex_mean('//textures/' + rel)


MAT = {
    'BlackPlastic': ('roughconductor', dict(c=[0.05] * 3, a=r2(0.3162), d='beckmann')),
    'BMWBlack': ('roughconductor', dict(c=[0.01] * 3, a=r2(0.1), d='ggx')),
    'BMWBlue': ('diffuse', dict(c=[0.03, 0.1899, 0.6])),
    'BMWSilver': ('roughconductor', dict(c=[0.3] * 3, a=r2(0.3162), d='beckmann')),
    'BMWWhite': ('diffuse', dict(c=[0.6] * 3)),
    'Brake': ('roughconductor', dict(c='brake.jpg', a=r2(0.3162), d='beckmann')),
    # car paint: Fresnel-weighted mix of a red glossy base and a white clear glossy -> rough plastic (red base + coat)
    'CarShellNew': ('roughplastic', dict(c=[0.7874, 0.081, 0.0272], a=r2(0.1), d='beckmann')),
    'Chrome': ('roughconductor', dict(c=[0.8] * 3, a=r2(0.4472), d='beckmann')),
    'ChromeMatte': ('roughconductor', dict(c=[0.26] * 3, a=r2(0.6 * 0.6325 + 0.4 * 0.2236), d='beckmann')),
    'Floor': ('roughplastic', dict(c=[0.0727, 0.0851, 0.1198], a=r2(0.3162), d='ggx')),
    'HeadlightChrome': ('roughconductor', dict(c=[0.8] * 3, a=r2(0.3162), d='beckmann')),
    'Interior': ('diffuse', dict(c=[0.02] * 3)),
    'Material': ('roughplastic', dict(c=[0.0374, 0.0, 0.0019], a=r2(0.1), d='ggx')),
    'MatteBlack': ('roughconductor', dict(c=[0.05] * 3, a=r2(0.7071), d='beckmann')),
    'Plate': ('roughplastic', dict(c='plate.PNG', a=r2(0.1), d='ggx')),
    'Tailight': ('roughconductor', dict(c='tailight.jpg', a=r2(0.7071), d='beckmann')),
    'TireRubber': ('diffuse', dict(c=[0.0072] * 3)),
    # glass (kept)
    'Glass': ('thindielectric', dict(ior=1.45)),
    'HeadlightGlass': ('thindielectric', dict(ior=1.45)),
    'HeadlightMatte': ('roughdielectric', dict(ior=1.45, a=r2(0.2357), d='beckmann')),
    # former emitters that are not emitters here (lighting change allowed): their emission colour as diffuse albedo
    'HeadLightAngelEye': ('diffuse', dict(c=[0.536, 0.7372, 0.8])),
    'HeadLightGlass': ('diffuse', dict(c=[0.64, 0.7225, 0.8])),
    'Emit': ('emitter', dict(radiance=[0.8 * 5.0] * 3)),
}


# front side only (no back-side patch set; mesh102 rule). Floor: never seen from below. Interior (cabin, albedo 0.02), TireRubber
# (albedo 0.007) and CarShellNew (the body shell's inner side faces the near-black cabin): their back sides are almost never seen,
# and dropping their back-side patch sets keeps ECRO training inside the 16 GB of the RTX 5080 (N 28,474 -> ~21k; probe: 17.5 GB peak).
ONE_SIDED = {'Floor', 'Interior', 'TireRubber', 'CarShellNew'}


def bsdf_xml(name):
    kind, p = MAT[name]
    c = p.get('c')
    if isinstance(c, str):
        c = tx(c)
    rgb = (lambda n, v: '<rgb name="%s" value="%g, %g, %g"/>' % (n, v[0], v[1], v[2]))
    if kind == 'diffuse':
        inner = '<bsdf type="diffuse">%s</bsdf>' % (rgb('reflectance', c))
    elif kind == 'roughconductor':
        inner = ('<bsdf type="roughconductor"><string name="material" value="none"/><string name="distribution" value="%s"/>'
                 '<float name="alpha" value="%g"/>%s</bsdf>') % (p['d'], p['a'], rgb('specular_reflectance', c))
    elif kind == 'roughplastic':
        inner = ('<bsdf type="roughplastic"><string name="distribution" value="%s"/><float name="alpha" value="%g"/>'
                 '<float name="int_ior" value="1.5"/>%s</bsdf>') % (p['d'], p['a'], rgb('diffuse_reflectance', c))
    elif kind == 'thindielectric':
        return '<bsdf type="thindielectric"><float name="int_ior" value="%g"/></bsdf>' % p['ior']
    elif kind == 'roughdielectric':
        return ('<bsdf type="roughdielectric"><string name="distribution" value="%s"/><float name="alpha" value="%g"/>'
                '<float name="int_ior" value="%g"/></bsdf>') % (p['d'], p['a'], p['ior'])
    elif kind == 'emitter':
        return None
    if name in ONE_SIDED:
        return inner
    return '<bsdf type="twosided">%s</bsdf>' % inner


def write_ply(path, V, F):
    with open(path, 'wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
                 'element face %d\nproperty list uchar int vertex_indices\nend_header\n' % (len(V), len(F))).encode())
        f.write(np.asarray(V, np.float32).tobytes())
        rec = np.empty(len(F), dtype=[('n', 'u1'), ('i', '<i4', 3)])
        rec['n'] = 3; rec['i'] = F
        f.write(rec.tobytes())


dg = bpy.context.evaluated_depsgraph_get()
shapes, counts = [], {}
for inst in dg.object_instances:
    o = inst.object
    if o.type != 'MESH' or o.hide_render:
        continue
    me = o.to_mesh()
    me.calc_loop_triangles()
    M = inst.matrix_world.copy()
    Vw = np.array([b2m(M @ v.co) for v in me.vertices], np.float64)
    tri = np.array([t.vertices[:] for t in me.loop_triangles], np.int64).reshape(-1, 3)
    mi_ = np.array([t.material_index for t in me.loop_triangles], np.int64)
    slots = [s.material.name if s.material else None for s in o.material_slots]
    base = o.name.replace('.', '_')
    counts[base] = counts.get(base, -1) + 1
    for k, mname in enumerate(slots):
        sel = tri[mi_ == k]
        if len(sel) == 0 or mname is None:
            continue
        if o.name == 'Floor' and CROP is not None:
            # replace the 52 m cyclorama by its flat z = 0 part inside the crop box (Blender x, y): a quad facing up
            x0, x1, y0, y1 = CROP
            Q = np.array([b2m((x0, y0, 0.0)), b2m((x1, y0, 0.0)), b2m((x1, y1, 0.0)), b2m((x0, y1, 0.0))])
            sid = '%s__%02d__%s' % (base, counts[base], mname)
            write_ply(os.path.join(OUT, 'meshes', sid + '.ply'), Q, np.array([[0, 1, 2], [0, 2, 3]]))
            shapes.append(dict(id=sid, object=o.name, instance=counts[base], material=mname, tris=2))
            continue
        if MAT[mname][0] == 'emitter':
            # Cycles mesh emission is two-sided; a Mitsuba area emitter emits along the face normal: orient it downwards
            a, b, c3 = Vw[sel[:, 0]], Vw[sel[:, 1]], Vw[sel[:, 2]]
            up = np.cross(b - a, c3 - a)[:, 1] > 0
            sel = sel.copy(); sel[up] = sel[up][:, ::-1]
        used, inv = np.unique(sel.ravel(), return_inverse=True)
        sid = '%s__%02d__%s' % (base, counts[base], mname)
        write_ply(os.path.join(OUT, 'meshes', sid + '.ply'), Vw[used], inv.reshape(-1, 3))
        shapes.append(dict(id=sid, object=o.name, instance=counts[base], material=mname, tris=int(len(sel))))
    o.to_mesh_clear()

shapes.sort(key=lambda s: s['id'])
cams = {}
for o in bpy.data.objects:
    if o.type != 'CAMERA':
        continue
    M = o.matrix_world
    org = b2m(M.translation)
    fwd = b2m(M.to_3x3() @ __import__('mathutils').Vector((0, 0, -1)))
    up = b2m(M.to_3x3() @ __import__('mathutils').Vector((0, 1, 0)))
    fov = math.degrees(2 * math.atan(o.data.sensor_width / 2 / o.data.lens))   # horizontal (sensor fit AUTO, 16:9)
    cams[o.name] = dict(origin=list(org), target=[org[i] + fwd[i] for i in range(3)], up=list(up), fov_deg=fov)

c = cams['Camera']
xml = ['<scene version="3.0.0">', '<default name="resx" value="640"/>', '<default name="resy" value="360"/>',
       '<integrator type="path"><integer name="max_depth" value="8"/></integrator>',
       '<sensor type="perspective"><string name="fov_axis" value="x"/><float name="fov" value="%g"/>' % c['fov_deg'],
       '<transform name="to_world"><lookat origin="%g, %g, %g" target="%g, %g, %g" up="%g, %g, %g"/></transform>'
       % tuple(c['origin'] + c['target'] + c['up']),
       '<sampler type="independent"><integer name="sample_count" value="64"/></sampler>',
       '<film type="hdrfilm"><integer name="width" value="$resx"/><integer name="height" value="$resy"/>'
       '<rfilter type="box"/></film></sensor>']
for s in shapes:
    b = bsdf_xml(s['material'])
    if b is None:   # area emitter
        em = MAT[s['material']][1]['radiance']
        xml.append('<shape type="ply" id="%s"><string name="filename" value="meshes/%s.ply"/>'
                   '<boolean name="face_normals" value="true"/>'
                   '<bsdf type="diffuse"><rgb name="reflectance" value="0, 0, 0"/></bsdf>'
                   '<emitter type="area"><rgb name="radiance" value="%g, %g, %g"/></emitter></shape>' % (s['id'], s['id'], *em))
    else:
        xml.append('<shape type="ply" id="%s"><string name="filename" value="meshes/%s.ply"/>'
                   '<boolean name="face_normals" value="true"/>%s</shape>' % (s['id'], s['id'], b))
xml.append('</scene>')
open(os.path.join(OUT, 'scene_bmw118b.xml'), 'w').write('\n'.join(xml))
json.dump(dict(shapes=shapes, cameras=cams, floor_crop=CROP, material_map={k: [v[0], {kk: vv for kk, vv in v[1].items()}] for k, v in MAT.items()}),
          open(os.path.join(OUT, 'export_bmw118b.json'), 'w'), indent=1)
print('EXPORTED', len(shapes), 'shapes', sum(s['tris'] for s in shapes), 'tris')
