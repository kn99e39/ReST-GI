"""WL129 synthetic fixture scenes (Mitsuba load_dict from written PLY meshes; every shape named so it can be posed).

Development fixtures (designated for pipeline debugging and precision sizing only): D1 box_on_floor, D2 plates_gap.
Held-out fixtures: H1 reflector_room, H2 near_contact, H3 occluder. Tessellation families: fixtures129.tess_family.
Materials: 'diffuse' (reflectance 0.6 grey or coloured), 'glossy' (roughconductor Al, alpha 0.05), 'plastic' (roughplastic 0.1).
One rectangular area light (radiance 10) on the ceiling side, or as given.
"""
import math
from pathlib import Path

import numpy as np

import fixtures129 as X

ROOT = Path(__file__).resolve().parent


def bsdf(kind, rgb=(0.6, 0.6, 0.6)):
    if kind == 'diffuse':
        return {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': list(rgb)}}
    if kind == 'glossy':
        return {'type': 'roughconductor', 'material': 'Al', 'distribution': 'ggx', 'alpha': 0.05}
    if kind == 'plastic':
        return {'type': 'roughplastic', 'distribution': 'ggx', 'alpha': 0.1,
                'diffuse_reflectance': {'type': 'rgb', 'value': list(rgb)}}
    raise KeyError(kind)


def two(b):
    return {'type': 'twosided', 'bsdf': b}


def scene_dict(parts, outdir, light=None, res=(64, 64)):
    """parts: [(name, (V, F), bsdf_dict)] -> Mitsuba dict (PLY files written to outdir)."""
    outdir = Path(outdir)
    d = {'type': 'scene', 'integrator': {'type': 'path', 'max_depth': 8},
         'sensor': {'type': 'perspective', 'fov': 45, 'to_world': _look((0, 1.5, 4), (0, 0.5, 0)),
                    'film': {'type': 'hdrfilm', 'width': res[0], 'height': res[1]}}}
    for name, (V, F), b in parts:
        p = outdir / f'{name}.ply'
        X.write_ply(p, V, F)
        d[name] = {'type': 'ply', 'filename': str(p), 'bsdf': b, 'face_normals': True}
    if light is not None:
        c, half, normal, L = light
        V, F = _rect(c, half, normal)
        p = outdir / 'light.ply'
        X.write_ply(p, V, F)
        d['light'] = {'type': 'ply', 'filename': str(p), 'face_normals': True,
                      'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': [L, L, L]}},
                      'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [0.0, 0.0, 0.0]}}}
    return d


def _look(o, t, up=(0, 1, 0)):
    import mitsuba as mi
    return mi.ScalarTransform4f.look_at(origin=list(o), target=list(t), up=list(up))


def _rect(c, half, normal):
    n = np.asarray(normal, np.float64); n /= np.linalg.norm(n)
    e = np.eye(3)[np.argmin(np.abs(n))]
    u = e - n * (n @ e); u /= np.linalg.norm(u); v = np.cross(n, u)
    c = np.asarray(c, np.float64)
    org = c - half * u - half * v
    V, F = X.grid_quad(org, 2 * half * u, 2 * half * v, 1, 1)
    if np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]) @ n < 0:
        F = F[:, ::-1]
    return V, F


def room(size=(4.0, 2.6, 4.0), n=1):
    """Floor (y = 0), ceiling, four walls of an axis-aligned room centred on x = z = 0, normals inward."""
    W, H, D = size
    parts = []
    parts.append(('floor', X.grid_quad((-W / 2, 0, D / 2), (W, 0, 0), (0, 0, -D), n, n), bsdf('diffuse', (0.5, 0.5, 0.5))))
    parts.append(('ceiling', X.grid_quad((-W / 2, H, -D / 2), (W, 0, 0), (0, 0, D), n, n), bsdf('diffuse', (0.7, 0.7, 0.7))))
    parts.append(('wall_back', X.grid_quad((-W / 2, 0, -D / 2), (W, 0, 0), (0, H, 0), n, n), bsdf('diffuse', (0.7, 0.3, 0.3))))
    parts.append(('wall_front', X.grid_quad((W / 2, 0, D / 2), (-W, 0, 0), (0, H, 0), n, n), bsdf('diffuse', (0.6, 0.6, 0.6))))
    parts.append(('wall_left', X.grid_quad((-W / 2, 0, D / 2), (0, 0, -D), (0, H, 0), n, n), bsdf('diffuse', (0.3, 0.6, 0.3))))
    parts.append(('wall_right', X.grid_quad((W / 2, 0, -D / 2), (0, 0, D), (0, H, 0), n, n), bsdf('diffuse', (0.3, 0.3, 0.7))))
    return parts


def fixture(name, outdir):
    """Returns (scene dict, metadata). Geometry in metres."""
    L_ceiling = ((0.0, 2.59, 0.0), 0.4, (0, -1, 0), 12.0)
    if name == 'D1':        # box resting 2 mm above the floor, glossy plate near the back wall
        parts = room()
        parts.append(('box', X.box((0.2, 0.302, 0.1), (0.3, 0.3, 0.25), n=2), bsdf('diffuse', (0.8, 0.6, 0.2))))
        parts.append(('plate', X.grid_quad((-1.2, 0.4, -1.95), (0.5, 0, 0), (0, 0.5, 0), 2, 2), two(bsdf('glossy'))))
        meta = dict(movers=['box'])
    elif name == 'D2':      # two parallel plates 1 cm apart above the floor
        parts = room()
        parts.append(('plate_lo', X.box((0.0, 0.6, 0.0), (0.5, 0.01, 0.5), n=4), bsdf('diffuse', (0.7, 0.7, 0.7))))
        parts.append(('plate_hi', X.box((0.0, 0.63, 0.0), (0.5, 0.01, 0.5), n=4), bsdf('plastic', (0.2, 0.5, 0.8))))
        meta = dict(movers=['plate_hi'])
    elif name == 'H1':      # small reflectors in a room
        parts = room()
        for k, (x, z, ang) in enumerate(((-1.0, -1.2, 20), (0.8, -1.4, -35), (1.3, 0.6, 60), (-1.4, 0.9, -70))):
            a = math.radians(ang)
            u = np.array([math.cos(a), 0, math.sin(a)]) * 0.12
            parts.append((f'mirror{k}', X.grid_quad((x, 0.6 + 0.1 * k, z), u, (0, 0.12, 0), 1, 1), two(bsdf('glossy'))))
        parts.append(('pillar', X.box((0.0, 0.5, 0.0), (0.15, 0.5, 0.15), n=3), bsdf('diffuse', (0.8, 0.8, 0.6))))
        parts.append(('stool', X.box((-0.6, 0.25, 0.7), (0.2, 0.25, 0.2), n=2), bsdf('plastic', (0.6, 0.2, 0.2))))
        meta = dict(movers=['stool', 'mirror0'], small=['mirror0', 'mirror1', 'mirror2', 'mirror3'])
    elif name == 'H2':      # near contact: tilted box 5 mm from a wall corner, block on a plate with a 1 cm gap
        parts = room()
        R = _rot_y(25.0)
        V, F = X.box((0, 0, 0), (0.25, 0.25, 0.25), n=3)
        V = V @ R.T + np.array([1.5, 0.255, -1.45])
        parts.append(('tbox', (V, F), bsdf('diffuse', (0.2, 0.7, 0.7))))
        parts.append(('slab', X.box((-0.8, 0.05, 0.6), (0.6, 0.05, 0.4), n=3), bsdf('diffuse', (0.8, 0.8, 0.8))))
        parts.append(('block', X.box((-0.8, 0.31, 0.6), (0.2, 0.2, 0.2), n=3), bsdf('glossy')))
        meta = dict(movers=['tbox', 'block'])
    elif name == 'H3':      # occluder between two stationary facing panels
        parts = room()
        parts.append(('panel_a', X.grid_quad((-1.0, 0.3, -0.6), (0, 0, 1.2), (0, 1.0, 0), 4, 4), two(bsdf('diffuse', (0.8, 0.8, 0.8)))))
        parts.append(('panel_b', X.grid_quad((1.0, 0.3, 0.6), (0, 0, -1.2), (0, 1.0, 0), 4, 4), two(bsdf('plastic', (0.7, 0.6, 0.3)))))
        parts.append(('blocker', X.box((0.0, 0.8, -1.0), (0.1, 0.4, 0.3), n=2), bsdf('diffuse', (0.3, 0.3, 0.3))))
        meta = dict(movers=['blocker'])
    else:
        raise KeyError(name)
    return scene_dict(parts, Path(outdir) / name, light=L_ceiling), meta


def _rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
