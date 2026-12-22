"""Pose rules of the WL101 rooms (numpy only): which box and light poses are physically admissible.

The rule is geometric, not the training distribution: the boxes and the sphere stay inside the room, and do not
intersect each other or the stationary panel; lights stay inside the room and outside the objects. A box or the
sphere may rest on the floor (the fixture's own configurations do).
"""

import math

import numpy as np

ROOM_MIN, ROOM_MAX = np.array([-2.0, -2.0, 0.0]), np.array([2.0, 2.0, 3.0])
WALL_GAP = 1e-3         # distance kept from walls and ceiling (coplanar faces would be ambiguous hits)
OBJECT_GAP = 1e-3
LIGHT_GAP = 0.02


def box_axes(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def corners(box):
    c, h, ax = np.asarray(box["c"], np.float64), np.asarray(box["h"], np.float64), box_axes(box["yaw"])
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
    return c + (signs * h) @ ax


def obb_separated(c1, a1, h1, c2, a2, h2, gap=0.0):
    """Separating-axis test of two oriented boxes (rows of a are axes; a half extent may be zero): True if they are
    at least `gap` apart along some axis."""
    d = np.asarray(c2, np.float64) - np.asarray(c1, np.float64)
    axes = [*a1, *a2]
    for u in a1:
        for v in a2:
            w = np.cross(u, v)
            n = np.linalg.norm(w)
            if n > 1e-9:
                axes.append(w / n)
    for ax in axes:
        r1 = float(np.abs(a1 @ ax) @ h1)
        r2 = float(np.abs(a2 @ ax) @ h2)
        if abs(float(d @ ax)) > r1 + r2 + gap:
            return True
    return False


def point_box_distance(p, box):
    c, h, ax = np.asarray(box["c"], np.float64), np.asarray(box["h"], np.float64), box_axes(box["yaw"])
    local = (np.asarray(p, np.float64) - c) @ ax.T
    return float(np.linalg.norm(np.maximum(np.abs(local) - h, 0.0)))


def check_room(geom, lights, sphere, panel):
    """geom: {'A': box, 'B': box} with box = {'c', 'h', 'yaw'}; lights: [{'pos': ...}]; sphere: {'center', 'radius'};
    panel: {'center', 'half': [hy, hz]} (a rectangle with normal +x). Returns (ok, reason)."""
    sc, sr = np.asarray(sphere["center"], np.float64), float(sphere["radius"])
    pc = np.asarray(panel["center"], np.float64)
    p_axes, p_half = np.eye(3), np.array([0.0, float(panel["half"][0]), float(panel["half"][1])])
    if sc.shape != (3,) or not np.isfinite(sc).all():
        return False, "sphere: position is not finite"
    if (sc[:2] - sr < ROOM_MIN[:2] + WALL_GAP).any() or (sc[:2] + sr > ROOM_MAX[:2] - WALL_GAP).any():
        return False, "the sphere leaves the room"
    if sc[2] - sr < -1e-9 or sc[2] + sr > ROOM_MAX[2] - WALL_GAP:
        return False, "the sphere leaves the room (floor or ceiling)"
    if np.linalg.norm(np.maximum(np.abs(sc - pc) - p_half, 0.0)) < sr + OBJECT_GAP:
        return False, "the sphere intersects the panel"
    for k in "AB":
        b = geom[k]
        if not np.isfinite(np.asarray(b["c"], np.float64)).all() or not math.isfinite(float(b["yaw"])):
            return False, f"box {k}: pose is not finite"
        cs = corners(b)
        lo, hi = cs.min(0), cs.max(0)
        if (lo[:2] < ROOM_MIN[:2] + WALL_GAP).any() or (hi[:2] > ROOM_MAX[:2] - WALL_GAP).any():
            return False, f"box {k} leaves the room"
        if lo[2] < -1e-9 or hi[2] > ROOM_MAX[2] - WALL_GAP:
            return False, f"box {k} leaves the room (floor or ceiling)"
        if point_box_distance(sc, b) < sr + OBJECT_GAP:
            return False, f"box {k} intersects the sphere"
        if not obb_separated(np.asarray(b["c"], np.float64), box_axes(b["yaw"]), np.asarray(b["h"], np.float64),
                             pc, p_axes, p_half, OBJECT_GAP):
            return False, f"box {k} intersects the panel"
    a, b = geom["A"], geom["B"]
    if not obb_separated(np.asarray(a["c"], np.float64), box_axes(a["yaw"]), np.asarray(a["h"], np.float64),
                         np.asarray(b["c"], np.float64), box_axes(b["yaw"]), np.asarray(b["h"], np.float64), OBJECT_GAP):
        return False, "the boxes intersect"
    for i, l in enumerate(lights):
        p = np.asarray(l["pos"], np.float64)
        if not np.isfinite(p).all():
            return False, f"light {i}: position is not finite"
        if (p < ROOM_MIN + LIGHT_GAP).any() or (p > ROOM_MAX - LIGHT_GAP).any():
            return False, f"light {i} leaves the room"
        if np.linalg.norm(p - sc) < sr + LIGHT_GAP:
            return False, f"light {i} is inside the sphere"
        for k in "AB":
            if point_box_distance(p, geom[k]) < LIGHT_GAP:
                return False, f"light {i} is inside box {k}"
    return True, ""
