"""CPU stand-in backend (numpy only): a ray-cast room with two boxes, a sphere and a point light.

It exists to exercise the engine loop, the server and the browser client without a GPU and without the trained
components. Its images and timings say nothing about CoFLO: the "state" is a constant ambient term that a build
replaces after a sleep proportional to the chosen budget.
"""

import math
import time

import numpy as np

from . import camera as CAM
from .engine import Aborted

ROOM_MIN, ROOM_MAX = np.array([-2.0, -2.0, 0.0]), np.array([2.0, 2.0, 3.0])
SPHERE_C, SPHERE_R = np.array([0.9, 0.4, 0.4]), 0.4
BOXES = {"boxA": dict(half=[0.35, 0.35, 0.35], albedo=[0.55, 0.45, 0.35]),
         "boxB": dict(half=[0.22, 0.22, 0.5], albedo=[0.35, 0.5, 0.6])}
DEFAULT = {"boxA": dict(pos=[-0.05, -0.25, 1.75], yaw=0.0), "boxB": dict(pos=[0.2, 1.45, 0.5], yaw=0.349),
           "light0": dict(pos=[-0.6, -0.8, 2.4], yaw=0.0)}
CAMERA = dict(origin=[0.4, -6.2, 1.7], target=[0.0, 0.5, 1.2], fov_deg=40.0)
INTENSITY = 12.0
MOCK_PATCHES = 18               # a "patch" of the stand-in is a face of a box or of the room; the sphere has none


def _axes(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


class MockBackend:
    def __init__(self, resolution=256, delay_scale=1.0):
        self.res = int(resolution)
        self.delay_scale = delay_scale
        self._config = {k: dict(pos=list(v["pos"]), yaw=v["yaw"]) for k, v in DEFAULT.items()}
        self._camera = dict(CAMERA)
        self._state = None              # ambient level of the "state", None before the first build
        self._rounds = 0

    # ------------------------------------------------------------------------------------------ description
    def describe(self):
        objects = []
        for name, b in BOXES.items():
            h = b["half"]
            objects.append(dict(id=name, label=name, kind="box", half=h, yaw=True,
                                bounds=dict(min=[-2 + h[0], -2 + h[1], h[2]], max=[2 - h[0], 2 - h[1], 3 - h[2]]),
                                trained=None))
        objects.append(dict(id="light0", label="point light", kind="light", yaw=False,
                            bounds=dict(min=[-1.9, -1.9, 0.1], max=[1.9, 1.9, 2.9]), trained=None))
        return dict(name="mock", title="Mock room (CPU stand-in, not CoFLO)", up="z", objects=objects,
                    static=[dict(kind="sphere", center=SPHERE_C.tolist(), radius=SPHERE_R)],
                    patches=MOCK_PATCHES, patch_surfaces=[["boxA", 0, 6], ["boxB", 6, 6], ["room", 12, 6]],
                    room=dict(min=ROOM_MIN.tolist(), max=ROOM_MAX.tolist()), backend="mock",
                    notes=["CPU stand-in: images and timings are not CoFLO results."])

    def config(self):
        return {k: dict(pos=list(v["pos"]), yaw=v["yaw"]) for k, v in self._config.items()}

    def default_config(self):
        return {k: dict(pos=list(v["pos"]), yaw=v["yaw"]) for k, v in DEFAULT.items()}

    def default_camera(self):
        return dict(CAMERA)

    def camera(self):
        return dict(self._camera)

    def validate(self, config):
        for name, b in BOXES.items():
            p, h = np.asarray(config[name]["pos"], float), np.asarray(b["half"])
            r = float(np.linalg.norm(h[:2]))
            if (p[:2] - r < ROOM_MIN[:2]).any() or (p[:2] + r > ROOM_MAX[:2]).any() or p[2] - h[2] < -1e-9 or p[2] + h[2] > 3:
                return False, f"{name} leaves the room"
            if np.linalg.norm(p - SPHERE_C) < np.linalg.norm(h) + SPHERE_R:
                return False, f"{name} overlaps the sphere"
        a, b = (np.asarray(config[n]["pos"], float) for n in BOXES)
        if np.linalg.norm(a - b) < sum(np.linalg.norm(v["half"]) for v in BOXES.values()):
            return False, "the boxes overlap"
        p = np.asarray(config["light0"]["pos"], float)
        if (p <= ROOM_MIN + 0.05).any() or (p >= ROOM_MAX - 0.05).any():
            return False, "the light leaves the room"
        return True, ""

    # ------------------------------------------------------------------------------------------ edits
    def apply_scene(self, config):
        t0 = time.perf_counter()
        self._config = {k: dict(pos=[float(x) for x in v["pos"]], yaw=float(v.get("yaw", 0.0))) for k, v in config.items()}
        return dict(scene_update=round((time.perf_counter() - t0) * 1000, 3))

    def set_camera(self, camera):
        CAM.basis(camera["origin"], camera["target"], "z", camera["fov_deg"])
        self._camera = dict(origin=list(camera["origin"]), target=list(camera["target"]), fov_deg=float(camera["fov_deg"]))

    def set_resolution(self, res):
        self.res = int(res)

    # ------------------------------------------------------------------------------------------ ray casting
    def _hit(self, o, d):
        """Nearest hit of rays o [n, 3] + t d [n, 3]: (t, normal, albedo, object index or 255)."""
        n = len(d)
        t = np.full(n, np.inf)
        normal = np.zeros((n, 3))
        albedo = np.zeros((n, 3))
        obj = np.full(n, 255, np.uint8)
        with np.errstate(divide="ignore", invalid="ignore"):
            planes = [(2, 0.0, [0.55] * 3), (2, 3.0, [0.7] * 3), (1, 2.0, [0.7] * 3), (0, -2.0, [0.65, 0.3, 0.25]),
                      (0, 2.0, [0.25, 0.5, 0.3])]
            for axis, value, alb in planes:
                tt = (value - o[:, axis]) / d[:, axis]
                p = o + tt[:, None] * d
                ok = (tt > 1e-6) & (tt < t) & (p >= ROOM_MIN - 1e-6).all(1) & (p <= ROOM_MAX + 1e-6).all(1)
                t[ok] = tt[ok]
                nn = np.zeros(3)
                nn[axis] = 1.0 if value <= 0 else -1.0
                normal[ok], albedo[ok], obj[ok] = nn, alb, 255
            for k, (name, b) in enumerate(BOXES.items()):
                c, ax, h = np.asarray(self._config[name]["pos"]), _axes(self._config[name]["yaw"]), np.asarray(b["half"])
                lo, ld = (o - c) @ ax.T, d @ ax.T
                t1, t2 = (-h - lo) / ld, (h - lo) / ld
                near, far = np.minimum(t1, t2), np.maximum(t1, t2)
                tn, tf = near.max(1), far.min(1)
                ok = (tn < tf) & (tn > 1e-6) & (tn < t)
                face = near.argmax(1)
                nl = np.zeros((n, 3))
                nl[np.arange(n), face] = -np.sign(ld[np.arange(n), face])
                t[ok] = tn[ok]
                normal[ok], albedo[ok], obj[ok] = (nl @ ax)[ok], b["albedo"], k
            oc = o - SPHERE_C
            bq = (oc * d).sum(1)
            disc = bq * bq - ((oc * oc).sum(1) - SPHERE_R ** 2)
            ts = -bq - np.sqrt(np.maximum(disc, 0))
            ok = (disc > 0) & (ts > 1e-6) & (ts < t)
            t[ok] = ts[ok]
            normal[ok] = ((o + ts[:, None] * d - SPHERE_C) / SPHERE_R)[ok]
            albedo[ok], obj[ok] = [0.8, 0.7, 0.55], 255
        return t, normal, albedo, obj

    def _primary(self):
        d = CAM.pixel_directions(self._camera["origin"], self._camera["target"], "z", self._camera["fov_deg"], self.res)
        d = d.reshape(-1, 3)
        o = np.broadcast_to(np.asarray(self._camera["origin"], float), d.shape)
        return o, d

    def ids(self):
        o, d = self._primary()
        return self._hit(o, d)[3].reshape(self.res, self.res)

    def patches(self):
        o, d = self._primary()
        t, normal, _, obj = self._hit(o, d)
        out = np.full(len(d), -1, np.int32)
        p = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d
        sphere = np.abs(np.linalg.norm(p - SPHERE_C, axis=1) - SPHERE_R) < 1e-6
        for k, ax in ((0, _axes(self._config["boxA"]["yaw"])), (1, _axes(self._config["boxB"]["yaw"])), (2, np.eye(3))):
            sel = (obj == (k if k < 2 else 255)) & np.isfinite(t) & ~sphere
            n = normal[sel] @ ax.T
            axis = np.abs(n).argmax(1)
            out[sel] = 6 * k + 2 * axis + (n[np.arange(len(n)), axis] > 0)
        return out.reshape(self.res, self.res)

    def trace(self, spp, seed):
        t0 = time.perf_counter()
        o, d = self._primary()
        t, normal, albedo, _ = self._hit(o, d)
        hit = np.isfinite(t)
        p = o + np.where(hit, t, 0.0)[:, None] * d
        light = np.asarray(self._config["light0"]["pos"], float)
        v = light - p
        dist = np.linalg.norm(v, axis=1)
        w = v / np.maximum(dist, 1e-9)[:, None]
        ts, _, _, _ = self._hit(p + normal * 1e-4, w)
        lit = hit & (ts > dist - 1e-3)
        cos = np.maximum((normal * w).sum(1), 0)
        direct = albedo / math.pi * (INTENSITY * cos / np.maximum(dist, 1e-3) ** 2 * lit)[:, None]
        rng = np.random.default_rng(seed)
        direct = direct * (1 + rng.normal(0, 0.25 / math.sqrt(spp), (len(direct), 1)))     # stand-in for sampling noise
        sample = dict(direct=direct.reshape(self.res, self.res, 3), albedo=(albedo * hit[:, None]).reshape(self.res, self.res, 3))
        return sample, dict(camera_trace=round((time.perf_counter() - t0) * 1000, 3))

    def shade(self, sample):
        t0 = time.perf_counter()
        state = None if self._state is None else sample["albedo"] * self._state
        return sample["direct"], state, dict(state_read=round((time.perf_counter() - t0) * 1000, 3))

    # ------------------------------------------------------------------------------------------ state
    def has_state(self):
        return self._state is not None

    def drop_state(self):
        self._state, self._rounds = None, 0

    def build(self, settings, seed, round_index, abort, progress):
        total = self.delay_scale * (0.15 + settings.launches * settings.packets / 4.0e7)
        stages = {}
        names = ("configuration", "source", "couple_E1", "generator", "couple_response_learned", "couple_response_explicit")
        for i, name in enumerate(names):
            progress(name)
            time.sleep(total / len(names))
            stages[name] = round(total / len(names) * 1000, 2)
            if i < len(names) - 1 and abort():
                raise Aborted(name)
        self._state = 0.12
        self._rounds = round_index + 1
        return stages

    def memory(self):
        return dict(backend="mock")
