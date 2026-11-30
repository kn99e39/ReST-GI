"""External benchmark inspection (read-only on original assets; outputs to <root>/inspection and datasets/external_benchmarks/inspection.json).
  python inspect_external.py [--preview]          (Mitsuba 3.6.4 CPU variants only; no GPU)
Per Mitsuba 3 scene: XML summary (shapes / OBJ files / BSDF types / emitters / sensors / integrator / media / textures), OBJ triangle
counts, missing-file check, load test (scalar_rgb), optional low-cost preview (scalar_rgb CPU, original sensor and lighting, 8 spp).
Pairwise file-level comparisons of scene versions (identical / differing / only-in-one, OBJ vertex & face counts, XML diff).
Animation summaries: DNR / NVF animation.json (entries resolved against shape ids), ReSTIR PT VeachAjarAnimated.pyscene (keyframes).
"""
import difflib, hashlib, json, re, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(json.loads((HERE / 'sources.json').read_text())['storage_root'])
O = ROOT / 'original'; INS = ROOT / 'inspection'


def bitterli(i):
    x = O / i / 'extracted'
    c = sorted(x.rglob('scene_v3.xml'))
    return c[0] if c else None


SCENES = {
    'dnr_dining_room': O / 'dnr_repo/repo/scenes/dining-room/scene.xml',
    'nvf_dining_room': O / 'nvf_repo/repo/scenes/dining-room/scene.xml',
    'nvf_veach_ajar': O / 'nvf_repo/repo/scenes/veach-ajar/scene.xml',
    'nvf_veach_ajar_dynamic': O / 'nvf_repo/repo/scenes/veach-ajar/dynamic_scene.xml',
    'bitterli_dining_room_mitsuba3': bitterli('bitterli_dining_room_mitsuba3'),
    'bitterli_veach_ajar_mitsuba3': bitterli('bitterli_veach_ajar_mitsuba3'),
    'bitterli_classroom_mitsuba3': bitterli('bitterli_classroom_mitsuba3'),
    'bitterli_living_room_3_mitsuba3': bitterli('bitterli_living_room_3_mitsuba3'),
    'transgi_lr3_original_xml': Path('C:/Users/dna10/TransGI-Reproduction-data/scenes/living-room-3/scene.xml'),
    'transgi_dining_room_original_xml': Path('C:/Users/dna10/TransGI-Reproduction-data/scenes/dining-room/scene.xml'),
}
PAIRS = [('dnr_dining_room', 'bitterli_dining_room_mitsuba3'), ('nvf_dining_room', 'dnr_dining_room'), ('nvf_dining_room', 'bitterli_dining_room_mitsuba3'),
         ('transgi_dining_room_original_xml', 'bitterli_dining_room_mitsuba3'), ('nvf_veach_ajar', 'bitterli_veach_ajar_mitsuba3'),
         ('transgi_lr3_original_xml', 'bitterli_living_room_3_mitsuba3')]
RESTIR_VEACH = O / 'restirpt_repo/repo/Source/RenderPasses/ReSTIRPTPass/Data/VeachAjar'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def obj_counts(p):
    v = f = t = 0
    with open(p, 'rb') as fh:
        for line in fh:
            if line.startswith(b'v '):
                v += 1
            elif line.startswith(b'f '):
                n = len(line.split()) - 1; f += 1; t += max(n - 2, 0)
    return {'vertices': v, 'faces': f, 'triangles': t}


def xml_summary(xp):
    root = ET.parse(xp).getroot(); base = xp.parent
    defaults = {d.get('name'): d.get('value') for d in root.iter('default')}
    shapes = [s for s in root.iter('shape')]
    files = sorted({s.find("string[@name='filename']").get('value') for s in shapes if s.find("string[@name='filename']") is not None})
    tex = sorted({e.get('value') for e in root.iter('string') if e.get('name') == 'filename' and not e.get('value', '').lower().endswith(('.obj', '.ply', '.serialized'))})
    bsdf_types = {}
    for b in root.iter('bsdf'):
        bsdf_types[b.get('type')] = bsdf_types.get(b.get('type'), 0) + 1
    em = [(e.get('type'), e.get('id')) for e in root.iter('emitter')]
    area = sum(1 for s in shapes if s.find('emitter') is not None)
    sens = []
    for s in root.iter('sensor'):
        g = {c.get('name'): c.get('value') for c in s if c.tag in ('float', 'string', 'integer')}
        film = s.find('film'); fd = {c.get('name'): c.get('value') for c in film} if film is not None else {}
        tw = s.find("transform[@name='to_world']"); twd = [(c.tag, dict(c.attrib)) for c in tw] if tw is not None else []
        sens.append({'type': s.get('type'), 'params': g, 'film': fd, 'to_world': twd})
    integ = [(i.get('type'), {c.get('name'): c.get('value') for c in i}) for i in root.iter('integrator')]
    media = [(m.get('type'), m.get('id')) for m in root.iter('medium')]
    missing = [f for f in files + tex if not (base / f).exists()]
    tri = {}; tot = 0
    for f in files:
        if (base / f).exists() and f.lower().endswith('.obj'):
            c = obj_counts(base / f); tri[f] = c; tot += c['triangles']
    shape_ids = [s.get('id') for s in shapes]
    shape_types = {}
    for s in shapes:
        shape_types[s.get('type')] = shape_types.get(s.get('type'), 0) + 1
    return {'xml': str(xp), 'xml_sha256': sha(xp), 'defaults': defaults, 'shape_count': len(shapes), 'shape_types': shape_types, 'shape_ids': shape_ids,
            'mesh_files': len(files), 'texture_files': tex, 'bsdf_types': bsdf_types, 'emitters': em, 'area_emitter_shapes': area,
            'sensors': sens, 'integrator': integ, 'media': media, 'missing_files': missing, 'total_triangles_obj': tot}


def compare(a, b):
    A, B = a.parent, b.parent
    fa = {p.relative_to(A).as_posix(): p for p in A.rglob('*') if p.is_file()}
    fb = {p.relative_to(B).as_posix(): p for p in B.rglob('*') if p.is_file()}
    same, diff = [], []
    for k in sorted(set(fa) & set(fb)):
        (same if fa[k].stat().st_size == fb[k].stat().st_size and sha(fa[k]) == sha(fb[k]) else diff).append(k)
    objd = {k: [obj_counts(fa[k]), obj_counts(fb[k])] for k in diff if k.lower().endswith('.obj')}
    xd = list(difflib.unified_diff(a.read_text(errors='replace').splitlines(), b.read_text(errors='replace').splitlines(), lineterm='', n=0))
    return {'a': str(a), 'b': str(b), 'identical': len(same), 'differing': diff, 'only_a': sorted(set(fa) - set(fb)), 'only_b': sorted(set(fb) - set(fa)),
            'obj_count_differences': objd, 'scene_xml_identical': a.read_bytes() == b.read_bytes(), 'scene_xml_diff_lines': len(xd), 'scene_xml_diff_head': xd[:80]}


def anim_json(p, xml):
    a = json.loads(p.read_text()); ids = set(xml_summary(xml)['shape_ids']) | {e.get('id') for e in ET.parse(xml).getroot().iter('emitter')}
    ent = []
    for kind in ('common', 'translate', 'rotate', 'scale'):
        for e in a.get(kind, []):
            names = e.get('shape_names', [])
            ent.append({'kind': kind, 'targets': names or e.get('param_name'), 'unresolved_targets': [n for n in names if n not in ids],
                        'start': e.get('start'), 'end': e.get('end'), 'axis': e.get('axis')})
    cam = a.get('camera', {})
    return {'file': str(p), 'sha256': sha(p), 'variables': len(ent), 'entries': ent, 'camera_active': cam.get('active'),
            'semantics': sorted({{'common': 'parameter change (material / emitter value)', 'translate': 'rigid translation', 'rotate': 'rigid rotation',
                                  'scale': 'uniform scale'}[x['kind']] for x in ent}) + (['camera motion'] if cam.get('active') else [])}


def pyscene_anim(p):
    t = p.read_text()
    anims = re.findall(r"Animation\('([^']+)',\s*(\w+),\s*([\d.]+)\)", t)
    return {'file': str(p), 'sha256': sha(p), 'animated_flag': re.search(r'AnimatedVersion\s*=\s*(\w+)', t).group(1),
            'animations': [{'name': n, 'node': nd, 'duration_s': float(d)} for n, nd, d in anims],
            'angles_deg': re.search(r'angleList\s*=\s*(\[[^\]]*\])', t).group(1) if 'angleList' in t else None,
            'times_s': re.search(r'timeList\s*=\s*(\[[^\]]*\])', t).group(1) if 'timeList' in t else None,
            'camera': re.findall(r'camera\.(position|target|up|focalLength)\s*=\s*([^\n]+)', t),
            'materials': len(re.findall(r"=\s*Material\('", t)), 'mesh_instances': len(re.findall(r'addMeshInstance', t)),
            'emissive': re.findall(r'emissiveColor\s*=\s*([^\n]+)', t)}


def load_and_preview(name, xp, preview):
    import mitsuba as mi
    out = {}
    try:
        mi.set_variant('scalar_rgb'); t0 = time.perf_counter(); sc = mi.load_file(str(xp))
        bb = sc.bbox()
        out['load_scalar_rgb'] = {'ok': True, 's': round(time.perf_counter() - t0, 2), 'shapes': len(sc.shapes()), 'emitters': len(sc.emitters()),
                                  'sensors': len(sc.sensors()), 'bbox_min': list(map(float, bb.min)), 'bbox_max': list(map(float, bb.max)),
                                  'film': list(map(int, sc.sensors()[0].film().size())) if sc.sensors() else None}
    except Exception as e:  # noqa: BLE001
        out['load_scalar_rgb'] = {'ok': False, 'error': repr(e)[:600]}
        return out
    if preview:
        try:
            mi.set_variant('scalar_rgb'); sc = mi.load_file(str(xp)); t0 = time.perf_counter()
            img = mi.render(sc, spp=8)
            d = INS / name; d.mkdir(parents=True, exist_ok=True)
            mi.util.write_bitmap(str(d / f'{name}_preview_original_camera_8spp.png'), img)
            out['preview'] = {'ok': True, 'file': str(d / f'{name}_preview_original_camera_8spp.png'), 's': round(time.perf_counter() - t0, 1), 'spp': 8,
                              'variant': 'scalar_rgb (CPU; LLVM backend unavailable)', 'note': 'identification only, not a reference'}
        except Exception as e:  # noqa: BLE001
            out['preview'] = {'ok': False, 'error': repr(e)[:600]}
    return out


def main():
    preview = '--preview' in sys.argv
    import mitsuba as mi
    res = {'mitsuba': mi.__version__, 'scenes': {}, 'comparisons': [], 'animations': {}}
    for n, xp in SCENES.items():
        if xp is None or not xp.exists():
            res['scenes'][n] = {'missing': str(xp)}; continue
        r = xml_summary(xp); r.update(load_and_preview(n, xp, preview)); res['scenes'][n] = r
        print('SCENE', n, r['shape_count'], r['total_triangles_obj'], r.get('load_scalar_rgb', {}).get('ok'), r.get('preview', {}).get('ok'), flush=True)
    for a, b in PAIRS:
        if SCENES[a] and SCENES[b] and SCENES[a].exists() and SCENES[b].exists():
            c = compare(SCENES[a], SCENES[b]); c['pair'] = [a, b]; res['comparisons'].append(c)
            print('CMP', a, b, c['identical'], len(c['differing']), len(c['only_a']), len(c['only_b']), c['scene_xml_identical'], flush=True)
    bv = SCENES['bitterli_veach_ajar_mitsuba3'].parent
    rv = {}
    for p in sorted(RESTIR_VEACH.rglob('*')):
        if p.is_file():
            k = p.relative_to(RESTIR_VEACH).as_posix(); q = bv / k
            rv[k] = 'identical' if q.exists() and sha(q) == sha(p) else ('differs' if q.exists() else 'only_restirpt')
    res['comparisons'].append({'pair': ['restirpt_veach_ajar', 'bitterli_veach_ajar_mitsuba3'], 'files': rv,
                               'restirpt_obj_counts': {k: obj_counts(RESTIR_VEACH / k) for k in rv if k.endswith('.obj')}})
    for n, (aj, xp) in {'dnr_dining_room': (O / 'dnr_repo/repo/scenes/dining-room/animation.json', SCENES['dnr_dining_room']),
                        'nvf_dining_room': (O / 'nvf_repo/repo/scenes/dining-room/animation.json', SCENES['nvf_dining_room']),
                        'nvf_veach_ajar': (O / 'nvf_repo/repo/scenes/veach-ajar/animation.json', SCENES['nvf_veach_ajar_dynamic'])}.items():
        if aj.exists():
            res['animations'][n] = anim_json(aj, xp)
    for f in ('VeachAjar.pyscene', 'VeachAjarAnimated.pyscene'):
        res['animations']['restirpt_' + f] = pyscene_anim(RESTIR_VEACH / f)
    (HERE / 'inspection.json').write_text(json.dumps(res, indent=1))
    print('INSPECT_DONE', flush=True)


if __name__ == '__main__':
    main()
