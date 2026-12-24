"""Pinhole camera of the playground viewport.

One camera model for every scene: origin, target, world up axis and a full field of view (square image). A camera ray
through image coordinates x, y in [-1, 1] (x right, y up) has direction forward + x right + y up, with right and up
scaled by tan(fov / 2); this is the ``pinhole()`` convention of the coflo scene adapter.

``PinholeRays`` generates the Dr.Jit camera rays. Origin and basis enter the kernel as opaque variables, so moving the
camera reuses the compiled kernel (a Python float would be baked into the kernel as a literal and every new pose
would compile a new one).
"""

import math

import numpy as np

UP = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def basis(origin, target, up_axis, fov_deg):
    """(origin, forward, right * s, up * s) as float64 arrays; forward is a unit vector, s = tan(fov / 2)."""
    o = np.asarray(origin, np.float64)
    f = np.asarray(target, np.float64) - o
    n = np.linalg.norm(f)
    if n < 1e-9:
        raise ValueError("camera origin and target coincide")
    f = f / n
    world_up = np.asarray(UP[up_axis], np.float64)
    r = np.cross(f, world_up)
    if np.linalg.norm(r) < 1e-6:
        raise ValueError("camera looks along the up axis")
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    s = math.tan(math.radians(float(fov_deg)) / 2)
    return o, f, r * s, u * s


def pixel_directions(origin, target, up_axis, fov_deg, resolution):
    """Unit ray directions [res, res, 3] through the pixel centres (row 0 is the top row)."""
    o, f, r, u = basis(origin, target, up_axis, fov_deg)
    c = (np.arange(resolution) + 0.5) * (2.0 / resolution) - 1.0
    x, y = np.meshgrid(c, -c)
    d = f[None, None] + x[..., None] * r[None, None] + y[..., None] * u[None, None]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def project(point, origin, target, up_axis, fov_deg):
    """World point -> (x, y, depth) in image coordinates (x, y in [-1, 1] inside the image, depth along forward)."""
    o, f, r, u = basis(origin, target, up_axis, fov_deg)
    v = np.asarray(point, np.float64) - o
    depth = float(v @ f)
    if depth <= 1e-9:
        return None
    return float(v @ r) / (float(r @ r) * depth), float(v @ u) / (float(u @ u) * depth), depth


def from_pinhole(o, f, r, u, distance):
    """A (origin, target, fov) camera from a scene adapter's pinhole(): target on the optical axis at `distance`."""
    o, f, r = (np.asarray(v, np.float64) for v in (o, f, r))
    f = f / np.linalg.norm(f)
    return dict(origin=o.tolist(), target=(o + f * float(distance)).tolist(),
                fov_deg=math.degrees(2 * math.atan(float(np.linalg.norm(r)))))


class PinholeRays:
    """Dr.Jit camera rays of the viewport camera; replaces a scene adapter's rays() / pinhole()."""

    def __init__(self, resolution, up_axis):
        self.resolution, self.up_axis = int(resolution), up_axis
        self.camera = None
        self._dr = None

    def set(self, camera):
        """camera: dict(origin, target, fov_deg). Raises ValueError for a degenerate pose."""
        import drjit as dr
        import mitsuba as mi
        o, f, r, u = basis(camera["origin"], camera["target"], self.up_axis, camera["fov_deg"])
        self.camera = dict(origin=[float(v) for v in camera["origin"]], target=[float(v) for v in camera["target"]],
                           fov_deg=float(camera["fov_deg"]))
        self._np = (o, f, r, u)
        op = lambda v: dr.opaque(mi.Float, float(v))
        self._dr = (mi.Point3f(op(o[0]), op(o[1]), op(o[2])), mi.Vector3f(op(f[0]), op(f[1]), op(f[2])),
                    mi.Vector3f(op(r[0]), op(r[1]), op(r[2])), mi.Vector3f(op(u[0]), op(u[1]), op(u[2])))

    def pinhole(self):
        return tuple(v.copy() for v in self._np)

    def rays(self, seed, spp, jitter=True):
        """(Ray3f, UInt32 pixel index), spp rays per pixel; pixel = row * resolution + column, row 0 at the top."""
        import drjit as dr
        import mitsuba as mi
        res = self.resolution
        n = res * res
        lane = dr.arange(mi.UInt32, n * spp)
        pixel = lane % n
        row, col = pixel // res, pixel % res
        if jitter:
            rg = mi.PCG32(size=n * spp, initstate=dr.opaque(mi.UInt64, int(seed) & 0xFFFFFFFFFFFF))
            jx, jy = rg.next_float32(), rg.next_float32()
        else:
            jx, jy = mi.Float(0.5), mi.Float(0.5)
        x = (mi.Float(col) + jx) * (2.0 / res) - 1.0
        y = 1.0 - (mi.Float(row) + jy) * (2.0 / res)
        o, f, r, u = self._dr
        d = dr.normalize(f + x * r + y * u)
        return mi.Ray3f(o + 0 * d, d), pixel

    def splat(self, point):
        """The inverse of rays(), for light traced toward the camera: (pixel, factor, unit direction to the camera,
        distance, inside the image). A packet of flux Phi scattered at `point` adds Phi f cos factor to the mean radiance
        of the pixel, cos at `point` toward the camera: factor = 1 / (distance^2 x the solid angle measure of the pixel)."""
        import drjit as dr
        import mitsuba as mi
        res = self.resolution
        o, f, r, u = self._dr
        v = point - o
        dist = dr.norm(v)
        depth = dr.dot(v, f)
        rr, uu = dr.squared_norm(r), dr.squared_norm(u)
        x, y = dr.dot(v, r) / (rr * depth), dr.dot(v, u) / (uu * depth)
        inside = (depth > 1e-6) & (dr.abs(x) < 1) & (dr.abs(y) < 1)
        cell = lambda t: mi.UInt32(dr.clamp(dr.floor(t * (.5 * res)), 0, res - 1))
        pixel = dr.select(inside, cell(1 - y) * res + cell(x + 1), 0)
        area = 4 * dr.sqrt(rr * uu) / (res * res)               # of a pixel on the film plane at depth 1
        factor = dist / (depth * depth * depth * area)          # 1 / (dist^2 cos^3 area), cos = depth / dist
        return pixel, factor, -v / dist, dist, inside
