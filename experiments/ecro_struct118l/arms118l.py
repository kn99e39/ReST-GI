"""WL118L arms: single-factor scene-structure variants of the WL118B BMW27 scene (necessity direction) and of the historical LR3
scene (sufficiency direction). Every variant is a deterministic XML transform of an authenticated source file; meshes, cameras,
emitters and every element that an arm does not name are unchanged (tests118l checks this element by element).

BMW27 source: WL118B scene_v2 `scene_bmw118b.xml` (sha256 6b8a253f..., flat shading, glass kept; the WL118B / WL118C data scene).
LR3 source:   TransGI conversion `scene_transgi.xml` as on LabServer69 (sha256 62583fb9..., the WL114 / WL118C / WL127 file).

Arms (name: change)
  B0  BASE                 none
  B1  FLOOR_DIFFUSE        Floor roughplastic (GGX alpha 0.1) -> diffuse with the same diffuse_reflectance
  B2  ALL_DIFFUSE          every opaque non-emitter BSDF -> diffuse; albedo = diffuse_reflectance (roughplastic), reflectance
                           (diffuse), specular_reflectance (roughconductor, material none = F 1); dielectrics unchanged
  B3  ROUGHEN              roughplastic / roughconductor alpha -> max(alpha, 0.25) (LR3 floor / sofa roughness); nothing else
  B4  ALBEDO_UP            diffuse albedos (diffuse.reflectance, roughplastic.diffuse_reflectance) with max channel < 0.6 are
                           scaled to max channel 0.6 (chroma kept); conductors, dielectrics and the emitter shape unchanged
  B5  ALL_DIFFUSE_ALBEDO_UP  B2 then B4
  B6  NO_GLASS             every shape whose BSDF is or wraps a dielectric / roughdielectric / thindielectric is removed
                           (datasets/bmw27/make_bmw27_noglass.py rule)
  B7  LIGHTS_NEAR_CAR      scene unchanged; a training light is kept only if it is within NEAR_CAR_M = 1.5 m of a car mesh
                           vertex (car = every shape except Floor__* and Light__*), on top of the unchanged WL114A rule
                           (uniform in the scene bbox, 0.15 m clearance, not inside a closed mesh, 0.3 m exclusions);
                           applied by gen118l to every light it samples (train, val and the two control lights)
  L0  BASE                 none
  L1  DARK                 Floor and Walls albedo -> the BMW27 floor albedo (0.0727, 0.0851, 0.1198); BSDF types and roughness
                           kept, as are all other parameters (Floor: GGX 0.25, int_ior 1.25, nonlinear true); the Floor wood
                           texture is replaced by that rgb
  L2  GLOSSY               Floor and Walls -> roughplastic GGX alpha 0.1, int_ior 1.5, their own albedo kept (Walls rgb 1,
                           Floor wood texture); every other roughplastic parameter at the Mitsuba default (ext_ior 1,
                           nonlinear false: the Floor's int_ior 1.25 / nonlinear true are replaced); two-sided wrapper kept
  L3  DARK_GLOSSY          Floor and Walls -> the BMW27 floor BSDF exactly (roughplastic GGX alpha 0.0999824, int_ior 1.5,
                           diffuse 0.0727, 0.0851, 0.1198); two-sided wrapper kept

    python arms118l.py make <bmw_src_xml> <lr3_src_xml> <out_dir>     -> <out_dir>/<arm>/scene.xml (+ asset links), arms.json
"""
import copy, hashlib, json, os, shutil, sys
import xml.etree.ElementTree as ET

BMW_ARMS = ['B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']
LR3_ARMS = ['L0', 'L1', 'L2', 'L3']
ARMS = BMW_ARMS + LR3_ARMS
NAMES = {'B0': 'BASE', 'B1': 'FLOOR_DIFFUSE', 'B2': 'ALL_DIFFUSE', 'B3': 'ROUGHEN', 'B4': 'ALBEDO_UP', 'B5': 'ALL_DIFFUSE_ALBEDO_UP',
         'B6': 'NO_GLASS', 'B7': 'LIGHTS_NEAR_CAR', 'L0': 'BASE', 'L1': 'DARK', 'L2': 'GLOSSY', 'L3': 'DARK_GLOSSY'}
DIELECTRICS = {'dielectric', 'roughdielectric', 'thindielectric'}
ROUGH_MIN = 0.25
ALBEDO_MAX = 0.6
BMW_FLOOR_ALBEDO = '0.0727, 0.0851, 0.1198'
BMW_FLOOR_ALPHA = '0.0999824'
NEAR_CAR_M = 1.5
CAR_EXCLUDE_PREFIX = ('Floor__', 'Light__')
LR3_TARGETS = ('Floor', 'Walls')


def scene_of(arm):
    return 'bmw' if arm.startswith('B') else 'lr3'


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


# ------------------------------------------------------------------ BSDF helpers (in place on an ElementTree element)
def inner(b):
    """The BSDF element that carries the reflectance (inside a twosided wrapper, if any)."""
    if b.get('type') == 'twosided':
        c = b.find('bsdf')
        return c if c is not None else b
    return b


def is_dielectric(b):
    return b.get('type') in DIELECTRICS or any(is_dielectric(c) for c in b.findall('bsdf'))


def rgb_of(b, name):
    e = b.find(f"rgb[@name='{name}']")
    return None if e is None else [float(x) for x in e.get('value').replace(',', ' ').split()]


def set_rgb(b, name, v):
    for e in list(b):
        if e.get('name') == name:
            b.remove(e)
    e = ET.SubElement(b, 'rgb', {'name': name, 'value': ', '.join(f'{x:.6g}' for x in v)})
    return e


def fmt(v):
    return [float(f'{x:.6g}') for x in v]


def to_diffuse(b):
    """Replace the reflecting BSDF (inside a wrapper) by diffuse with the albedo rule of B2. Returns (old type, albedo) or None."""
    i = inner(b)
    t = i.get('type')
    if t == 'roughplastic':
        alb = rgb_of(i, 'diffuse_reflectance')
    elif t == 'roughconductor':
        alb = rgb_of(i, 'specular_reflectance')
        if i.find("string[@name='material']") is None or i.find("string[@name='material']").get('value') != 'none':
            raise ValueError('ALL_DIFFUSE rule defined for material=none conductors only')
    elif t == 'diffuse':
        return None
    else:
        raise ValueError(f'ALL_DIFFUSE: unexpected BSDF {t}')
    if alb is None:
        raise ValueError(f'ALL_DIFFUSE: {t} without an rgb albedo')
    for c in list(i):
        i.remove(c)
    i.attrib.clear(); i.set('type', 'diffuse')
    ET.SubElement(i, 'rgb', {'name': 'reflectance', 'value': ', '.join(f'{x:.6g}' for x in alb)})
    return t, alb


def roughen(b):
    i = inner(b)
    if i.get('type') not in ('roughplastic', 'roughconductor'):
        return None
    e = i.find("float[@name='alpha']")
    a = float(e.get('value'))
    if a < ROUGH_MIN:
        e.set('value', f'{ROUGH_MIN}')
        return a, ROUGH_MIN
    return None


def albedo_up(b):
    i = inner(b)
    key = {'diffuse': 'reflectance', 'roughplastic': 'diffuse_reflectance'}.get(i.get('type'))
    if key is None:
        return None
    v = rgb_of(i, key)
    if v is None:
        raise ValueError(f'ALBEDO_UP: {i.get("type")} without rgb {key}')
    m = max(v)
    if m >= ALBEDO_MAX:
        return None
    w = [ALBEDO_MAX] * 3 if m <= 0 else [x * ALBEDO_MAX / m for x in v]
    set_rgb(i, key, w)
    return v, fmt(w)


# ------------------------------------------------------------------ BMW27
def bmw_transform(root, arm):
    log = []
    for sh in list(root.findall('shape')):
        sid = sh.get('id'); b = sh.find('bsdf')
        if b is None:
            continue
        emitter = sh.find('emitter') is not None
        if arm == 'B1' and sid.startswith('Floor__'):
            r = to_diffuse(b); log.append([sid, 'diffuse', r])
        if arm in ('B2', 'B5') and not emitter and not is_dielectric(b):
            r = to_diffuse(b)
            if r:
                log.append([sid, 'diffuse', r])
        if arm == 'B3' and not is_dielectric(b):
            r = roughen(b)
            if r:
                log.append([sid, 'alpha', r])
        if arm in ('B4', 'B5') and not emitter and not is_dielectric(b):
            r = albedo_up(b)
            if r:
                log.append([sid, 'albedo', r])
        if arm == 'B6' and is_dielectric(b):
            root.remove(sh); log.append([sid, 'removed', None])
    return log


# ------------------------------------------------------------------ LR3
def lr3_transform(root, arm):
    log = []
    if arm == 'L0':
        return log
    bsdfs = {b.get('id'): b for b in root.findall('bsdf') if b.get('id')}
    for sh in root.findall('shape'):
        sid = sh.get('id')
        if sid not in LR3_TARGETS:
            continue
        ref = sh.find('ref')
        if ref is not None:                                   # private copy of the referenced BSDF for this shape
            b = copy.deepcopy(bsdfs[ref.get('id')]); b.attrib.pop('id', None)
            k = list(sh).index(ref); sh.remove(ref); sh.insert(k, b)
        else:
            b = sh.find('bsdf')
        i = inner(b); t = i.get('type')
        if arm == 'L1':
            key = {'diffuse': 'reflectance', 'roughplastic': 'diffuse_reflectance'}[t]
            for c in list(i):
                if c.get('name') == key:
                    i.remove(c)
            set_rgb(i, key, [float(x) for x in BMW_FLOOR_ALBEDO.split(',')])
            log.append([sid, 'albedo', [t, BMW_FLOOR_ALBEDO]])
        elif arm in ('L2', 'L3'):
            if t == 'diffuse':
                alb = [c for c in i if c.get('name') == 'reflectance'][0]
            else:
                alb = [c for c in i if c.get('name') == 'diffuse_reflectance'][0]
            alb = copy.deepcopy(alb); alb.set('name', 'diffuse_reflectance')
            for c in list(i):
                i.remove(c)
            i.attrib.clear(); i.set('type', 'roughplastic')
            ET.SubElement(i, 'string', {'name': 'distribution', 'value': 'ggx'})
            ET.SubElement(i, 'float', {'name': 'alpha', 'value': '0.1' if arm == 'L2' else BMW_FLOOR_ALPHA})
            ET.SubElement(i, 'float', {'name': 'int_ior', 'value': '1.5'})
            if arm == 'L2':
                i.append(alb)
            else:
                ET.SubElement(i, 'rgb', {'name': 'diffuse_reflectance', 'value': BMW_FLOOR_ALBEDO})
            log.append([sid, 'bsdf', [t, 'roughplastic']])
    return log


# ------------------------------------------------------------------ make
def link_assets(src_dir, dst_dir, names):
    for n in names:
        s, d = os.path.join(src_dir, n), os.path.join(dst_dir, n)
        if os.path.exists(s) and not os.path.lexists(d):
            try:
                os.symlink(s, d)
            except OSError:
                shutil.copytree(s, d) if os.path.isdir(s) else shutil.copy2(s, d)


def make(bmw_xml, lr3_xml, out):
    os.makedirs(out, exist_ok=True)
    man = {'sources': {'bmw': {'path': bmw_xml, 'sha256': sha(bmw_xml)}, 'lr3': {'path': lr3_xml, 'sha256': sha(lr3_xml)}}, 'arms': {}}
    for arm in ARMS:
        src = bmw_xml if scene_of(arm) == 'bmw' else lr3_xml
        tree = ET.parse(src); root = tree.getroot()
        log = bmw_transform(root, arm) if scene_of(arm) == 'bmw' else lr3_transform(root, arm)
        d = os.path.join(out, arm); os.makedirs(d, exist_ok=True)
        link_assets(os.path.dirname(os.path.abspath(src)), d, ('meshes', 'models', 'textures', '_transgi_unit_sphere.obj'))
        xp = os.path.join(d, 'scene.xml')
        tree.write(xp + '.tmp', encoding='utf-8'); os.replace(xp + '.tmp', xp)
        ent = {'name': NAMES[arm], 'scene': scene_of(arm), 'xml_sha256': sha(xp), 'changes': log, 'n_changes': len(log)}
        if arm == 'B7':
            ent['light_rule'] = {'near_car_m': NEAR_CAR_M, 'car_exclude_prefix': list(CAR_EXCLUDE_PREFIX)}
        man['arms'][arm] = ent
    json.dump(man, open(os.path.join(out, 'arms.json'), 'w'), indent=1)
    return man


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        m = make(*sys.argv[2:5])
        print(json.dumps({a: (e['name'], e['n_changes']) for a, e in m['arms'].items()}))
