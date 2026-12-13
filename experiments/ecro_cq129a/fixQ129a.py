"""WL129A focused synthetic regression fixture R1 (numerical-boundary mechanisms diagnosed in WL129A; not tuned on any result).

R1 contains, inside one 8 m x 8 m room (floor diagonal through 25 cm cell corners, like the BMW27 floor):
  paint     a one-sided quad coplanar with the back wall and partly overlapping it, same orientation, separate object
            (the LR3 WhitePaint / Walls mechanism: cross-object coincident surfaces)
  sheet     one object holding a quad twice with opposite windings (the BMW27 lightsReflector mechanism: back-to-back coincident
            triangles of one object)
  crate     a closed box resting on the floor (contact: the box bottom coincides with the floor, opposite orientation)
  mover     a box with a needle triangle (height 1e-7 m on a 0.2 m base) floating 1 mm above its top face; it is the moved object
            (rigid translate / rotate / return), so its rebuild exercises the acceleration-structure dependence elsewhere and
            its needle exercises the posed correspondence check
Edits (protocol): mover translate (0.3, 0, 0.2), rotate 35 deg about y, translate (-0.3, 0, -0.2) composed, identity return.
"""
from pathlib import Path

import numpy as np

import cq129a as Q  # noqa: F401
import fixtures129 as X
import scenes129 as SC


def r1_parts():
    parts = SC.room(size=(8.0, 2.75, 8.0))
    # paint on the back wall (z = -4, normal +z): same orientation as the wall, overlapping 1.2 m x 0.8 m
    parts.append(('paint', X.grid_quad((-1.3, 0.55, -4.0), (1.2, 0, 0), (0, 0.8, 0), 3, 2), SC.bsdf('diffuse', (0.9, 0.9, 0.85))))
    # back-to-back sheet (one object, both windings of the same vertices)
    V, F = X.grid_quad((1.6, 0.3, -1.0), (0, 0, 0.9), (0, 0.9, 0), 2, 2)
    parts.append(('sheet', (V, np.concatenate([F, F[:, ::-1]])), SC.bsdf('diffuse', (0.4, 0.6, 0.8))))
    # crate resting on the floor (bottom face coincides with the floor)
    parts.append(('crate', X.box((-1.5, 0.3, 1.2), (0.35, 0.3, 0.3), n=2), SC.bsdf('diffuse', (0.7, 0.5, 0.3))))
    # mover: box with a needle triangle 1 mm above its top face
    Vb, Fb = X.box((0.6, 0.25, 0.4), (0.2, 0.25, 0.2), n=2)
    top = 0.5
    needle = np.array([[0.45, top + 1e-3, 0.25], [0.65, top + 1e-3, 0.25], [0.55, top + 1e-3, 0.25 + 1e-7]])
    Vm = np.concatenate([Vb, needle]); Fm = np.concatenate([Fb, np.array([[len(Vb), len(Vb) + 2, len(Vb) + 1]])])
    parts.append(('mover', (Vm, Fm), SC.bsdf('plastic', (0.6, 0.2, 0.2))))
    return parts


def fixture(outdir):
    L = ((0.0, 2.74, 0.0), 0.5, (0, -1, 0), 12.0)
    return SC.scene_dict(r1_parts(), Path(outdir) / 'R1', light=L), dict(movers=['mover'])


EDITS = [{'id': 'mover_sequence', 'movers': {'objects': ['mover']},
          'steps': [{'op': 'translate', 'd': [0.3, 0, 0.2]}, {'op': 'rotate', 'axis': [0, 1, 0], 'deg': 35.0},
                    {'op': 'translate', 'd': [-0.3, 0, -0.2]}, {'op': 'identity'}]}]
