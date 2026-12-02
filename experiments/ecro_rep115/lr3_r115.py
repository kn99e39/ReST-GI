"""WL115 practical-scene adapter: the imported WL114C VDEN F LR3 runtime (living-room-3, glass removed, static, Mitsuba 3.6.4 /
Dr.Jit 1.0.5, the Main TransGI venv) translated into the common reconstruction contract. Runs only in that environment.

Transport (frozen, not modified): pt114a.Ctx (imported unchanged at ecro_lr3_adapter 57251d1a via WL113's sync) in its native
'ecro' mode: camera event 1 and 2 with NEE (LOW = e1 + e2) and the learned table read at the event-2 vertex (HIGH = hl, camera
events 3..K*); the table of the pre-declared primary checkpoint VDEN F_10202 for the scene's own area light is regenerated from
the authenticated checkpoint by the eval114c statements (model86 factors + apply, SceneLights(64)).

Experiment-local (the adapter; nothing of the transport changes):
  * camera: a perspective sensor built per view (origin, target, up, fov, resolution) instead of the scene file's sensor;
    pixel / sub-sample positions as pt114a.Ctx.gen_rays (pos = ((x + jx) / W, (y + jy) / H), sensor.sample_ray);
  * frame9: pt114a.Ctx.render statements ('ecro', kmax = 2, the table B) with the camera's sensor and the WL111 splitmix64
    launch-seed rule (main-stream value splitmix64((seed << 16) + launch); independent replicates), accumulation per launch
    as pt114a.Ctx.accum -> (9, H, W) float64 host: e1, e2, hl (same component order as the SSS frame9: E1, E2, HIGH);
  * guide_pass: one deterministic primary-ray pass on an n x n sub-pixel-centre lattice: surface keys (Mitsuba shape registry
    id of the hit, -1 miss), SCF-9, mean camera-facing geometric normal and hit distance over hit sub-samples, hit fraction,
    and the material descriptor = the evaluated diffuse reflectance of the hit surface at the hit point
    (BSDF.eval_diffuse_reflectance: textures evaluated at the hit uv; the SSS fixture's lam_0 analogue); mean over hit
    sub-samples (3) and the sub-sample std of its luminance (1). ROI ids (evaluation only) on request.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for d in (EXP / "ecro_lr3_114a", EXP / "ecro86", EXP / "ecro_lr3_102"):     # eval114c's import order
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
os.environ.pop("WL102_AREA_FLOOR", None)
import pt114a as P  # noqa: E402

mi, dr = P.mi, P.dr
F, U, I32 = P.F, P.U, P.I32
M64 = (1 << 64) - 1
LUMA = np.array([0.2126, 0.7152, 0.0722])


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def launch_seed(s, launch):
    return splitmix64(((int(s) << 16) + int(launch)) & M64)


def sensor(cam, res):
    """cam: origin, target, up, fov_deg (horizontal) -> a pinhole perspective sensor at res = (W, H)."""
    W, H = res
    return mi.load_dict({"type": "perspective", "fov": float(cam["fov_deg"]), "fov_axis": "x",
                         "to_world": mi.ScalarTransform4f().look_at(origin=cam["origin"], target=cam["target"], up=cam.get("up", [0, 1, 0])),
                         "film": {"type": "hdrfilm", "width": int(W), "height": int(H), "rfilter": {"type": "box"}},
                         "sampler": {"type": "independent", "sample_count": 1}})


class LR3:
    """The LR3 runtime with a resident scene / patch context and the primary transport table."""

    def __init__(self, xml, table=None):
        t0 = time.perf_counter()
        self.scene = P.load_scene(xml)
        self.ctx = P.Ctx(self.scene)
        self.N = self.ctx.N
        self.L = P.SceneLights(64)
        self.B = None
        if table is not None:
            self.set_table(table)
        self.shape_ids = [s.id() for s in self.scene.shapes()]
        self.init_seconds = time.perf_counter() - t0

    def set_table(self, B):
        self.Bnp = np.ascontiguousarray(B, np.float32)
        self.B = P.fl(self.Bnp)

    @staticmethod
    def table_from_checkpoint(ctx, model_dir, data_root):
        """eval114c.main statements for one checkpoint: GeoState from the WL114A dataset geometry, the scene-light source encoding,
        model86 factors(input_state(gs)) and apply -> B (N, NB, 3) float32 and the source s."""
        import torch
        import model86 as M
        import train102 as TRN
        gs, rows = TRN.geostate(Path(data_root))
        s = ctx.source(P.SceneLights(64))
        model = M.ECRO().to(torch.device("cuda"))
        model.mat_states = rows
        model.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location="cuda"))
        model.eval()
        with torch.no_grad():
            f = model.factors(TRN.input_state(gs))
            B = model.apply(f, gs, torch.as_tensor(s, device="cuda")[None])[0]
        return B.detach().cpu().numpy().astype(np.float32), s

    # ---------------------------------------------------------------- frames
    def gen_rays(self, sens, res, b, rng, centre=False):
        W, H = res
        n = W * H
        lane = dr.arange(U, n * b)
        pix = lane % n
        jx, jy = (rng.next_float32(), rng.next_float32()) if not centre else (F(0.5), F(0.5))
        pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
        ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
        return mi.Ray3f(ray), pix

    def frame9(self, cam, res, spp, seed_, b=16, sens=None, seed_mode="splitmix"):
        """pt114a.Ctx.render statements ('ecro', kmax 2) with this camera and splitmix launches -> (9, H, W) float64 host.
        seed_mode 'native' (seed * 1000003 + launch, pt114a's rule) only for the instrumented / uninstrumented equivalence test."""
        W, H = res
        sens = sens or sensor(cam, res)
        acc = None
        done, launch = 0, 0
        while done < spp:
            bb = min(b, spp - done)
            sv = launch_seed(seed_, launch) if seed_mode == "splitmix" else int(seed_) * 1000003 + launch
            sd = dr.opaque(mi.UInt64, sv)
            N = W * H * bb
            rng = mi.PCG32(size=N, initstate=sd, initseq=mi.UInt64(0))
            ray, pix = self.gen_rays(sens, res, bb, rng)
            out, _ = self.ctx.trace(ray, N, rng, sd, "MI", 2, self.L, "ecro", B=self.B)
            a = P.Ctx.accum(out, pix, W * H)
            if acc is None:
                acc = a
            else:
                for k, v in a.items():
                    acc[k] = acc[k] + v
            done += bb
            launch += 1
        o = np.zeros((9, H, W))
        for j, name in enumerate(("e1", "e2", "hl")):
            for c in range(3):
                key = f"{name}{c}"
                if key in acc:
                    o[3 * j + c] = acc[key].reshape(H, W) / spp
        return o

    def frame9_dev(self, cam, res, spp, seed_, b=16, sens=None):
        """frame9 statements with the per-pixel accumulation kept on the device (timing path) -> torch (9, H, W) float32."""
        import torch
        W, H = res
        sens = sens or sensor(cam, res)
        n = W * H
        bufs = [dr.zeros(F, n) for _ in range(9)]
        done, launch = 0, 0
        names = [f"{nm}{c}" for nm in ("e1", "e2", "hl") for c in range(3)]
        while done < spp:
            bb = min(b, spp - done)
            sd = dr.opaque(mi.UInt64, launch_seed(seed_, launch))
            N = n * bb
            rng = mi.PCG32(size=N, initstate=sd, initseq=mi.UInt64(0))
            ray, pix = self.gen_rays(sens, res, bb, rng)
            out, _ = self.ctx.trace(ray, N, rng, sd, "MI", 2, self.L, "ecro", B=self.B)
            vals = [out.get(k, F(0.0)) for k in names]
            dr.eval(vals, pix)
            for k_ in range(9):
                dr.scatter_reduce(dr.ReduceOp.Add, bufs[k_], vals[k_], pix)
            done += bb
            launch += 1
        dr.eval(bufs)
        dr.sync_thread()
        return torch.stack([b_.torch() for b_ in bufs]).view(9, H, W) * (1.0 / spp)

    # ---------------------------------------------------------------- guides
    def shape_key(self, si):
        return dr.select(si.is_valid(), I32(dr.reinterpret_array(U, si.shape)), I32(-1))

    def guide_pass(self, cam, res, nsub, material=True, scf=True, ids=False, sens=None, fused=True):
        import torch
        import surf_r115 as SF
        W, H = res
        sens = sens or sensor(cam, res)
        n = W * H
        m = nsub * nsub
        lane = dr.arange(U, n * m)
        pix = lane % n
        sub = lane // n
        jx = (F(sub % nsub) + 0.5) / nsub
        jy = (F(sub // nsub) + 0.5) / nsub
        pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
        ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
        ray = mi.Ray3f(ray)
        si = self.scene.ray_intersect(ray, mi.Bool(True))
        ok = si.is_valid()
        key = self.shape_key(si)
        d = ray.d
        nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
        lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
        for q, comp in enumerate((nn.x, nn.y, nn.z)):
            lanes[f"n{q}"] = dr.select(ok, comp, 0.)
        if material:
            a = si.bsdf().eval_diffuse_reflectance(si, ok)
            for c, comp in enumerate((a.x, a.y, a.z)):
                lanes[f"a{c}"] = dr.select(ok, comp, 0.)
        if ids:
            sid = self.ctx.shape_id(si)
            pid, bn = self.ctx.patch_bin(si, sid, -ray.d)
            lanes_i = {"sid": dr.select(ok, I32(sid), I32(-1)), "pid": dr.select(ok, pid, I32(-1)),
                       "bin": dr.select(ok, I32(bn), I32(-1))}
            for q, comp in enumerate((si.p.x, si.p.y, si.p.z)):
                lanes[f"p{q}"] = dr.select(ok, comp, 0.)
        names = sorted(lanes)
        dr.eval([lanes[k] for k in names], key, *([lanes_i[k] for k in sorted(lanes_i)] if ids else []))
        dr.sync_thread()
        L = {k: lanes[k].torch().view(m, H, W) for k in names}
        keys = key.torch().view(m, H, W).to(torch.int32).contiguous()
        okb = L["ok"] > 0
        cnt = L["ok"].sum(0)
        w = cnt.clamp(min=1.0)
        g = {"keys": keys, "normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w,
             "valid_frac": cnt / m}
        if scf:
            g["scf"] = SF.scf(keys, fused=fused)
        if material:
            alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
            g["alb"] = alb.sum(0) / w
            lum = (alb * torch.as_tensor(LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
            mean_l = lum.sum(0) / w
            g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
        if ids:
            c0 = (nsub // 2) * nsub + nsub // 2
            I = {k: lanes_i[k].torch().view(m, H, W).long() for k in lanes_i}
            miss = ~okb
            for k in ("pid", "sid"):
                v = I[k]
                vmin = torch.where(miss, torch.full_like(v, 2 ** 31), v).amin(0)
                vmax = torch.where(miss, torch.full_like(v, -1), v).amax(0)
                g[f"{k}_mixed"] = (vmax >= 0) & (vmin != vmax)
            for k in ("sid", "pid", "bin"):
                g[k] = I[k][c0]
            g["p"] = torch.stack([L[f"p{q}"][c0] for q in range(3)], -1)
            if material:
                g["alb_c"] = torch.stack([L[f"a{c}"][c0] for c in range(3)])
        return g


# ------------------------------------------------------------------------------------------------ cameras
def room_bounds(lr3):
    """Axis-aligned bounds of the Walls mesh (the room shell) in world space (y up)."""
    for s in lr3.scene.shapes():
        if s.id() == "Walls":
            b = s.bbox()
            return np.array([b.min.x, b.min.y, b.min.z]), np.array([b.max.x, b.max.y, b.max.z])
    raise KeyError("Walls")


def camera_candidates(lr3, seed_, n_max=4000):
    """Random interior cameras (pre-declared rule): origin uniform in the room shell shrunk by 0.35 m horizontally, height
    0.5-1.9 m above the floor; target: with probability 0.6 a uniformly chosen point of a uniformly chosen non-shell shape's
    bounding box (furniture / objects), else a uniform point in the shell; distance origin-target >= 1.0 m; horizontal fov
    U(40, 65) deg; up = +y."""
    lo, hi = room_bounds(lr3)
    rs = np.random.default_rng(seed_)
    objs = [s.bbox() for s in lr3.scene.shapes() if s.id() not in ("Walls", "Floor") and not s.is_emitter()]
    k = 0
    while k < n_max:
        k += 1
        o = np.array([rs.uniform(lo[0] + 0.35, hi[0] - 0.35), lo[1] + rs.uniform(0.5, 1.9), rs.uniform(lo[2] + 0.35, hi[2] - 0.35)])
        if rs.random() < 0.6:
            b = objs[int(rs.integers(len(objs)))]
            t = np.array([rs.uniform(b.min.x, b.max.x), rs.uniform(b.min.y, b.max.y), rs.uniform(b.min.z, b.max.z)])
        else:
            t = rs.uniform(lo, hi)
        if np.linalg.norm(t - o) < 1.0:
            continue
        yield {"origin": o.tolist(), "target": t.tolist(), "up": [0.0, 1.0, 0.0], "fov_deg": float(rs.uniform(40, 65))}


def accept_camera(lr3, cam, res=(160, 90)):
    """Geometric acceptance (no radiance): >= 99 % of centre rays hit; >= 97 % of hits are front-facing w.r.t. the shape's
    geometric normal orientation as seen (not inside a closed object: |cos| test on the twosided shell is replaced by the
    patch lookup succeeding (pid >= 0) for >= 97 % of hits); 1st-percentile hit distance >= 0.30 m; >= 5 distinct shapes."""
    g = lr3.guide_pass(cam, res, 1, material=False, scf=False, ids=True)
    ok = g["valid_frac"] > 0
    hit = float(ok.float().mean())
    pid_ok = float((g["pid"][ok] >= 0).float().mean()) if bool(ok.any()) else 0.0
    t = g["depth"][ok]
    p1 = float(t.quantile(0.01)) if t.numel() else 0.0
    nshape = int(len(set(g["sid"][ok].tolist())))
    rec = {"hit": hit, "pid_ok": pid_ok, "depth_p01": p1, "nshape": nshape}
    rec["accepted"] = bool(hit >= 0.99 and pid_ok >= 0.97 and p1 >= 0.30 and nshape >= 5)
    return rec


def _dir(c):
    d = np.asarray(c["target"], float) - np.asarray(c["origin"], float)
    return d / np.linalg.norm(d)


def far_enough(cam, others, dmin=0.75, amin=15.0):
    for f in others:
        if np.linalg.norm(np.asarray(cam["origin"]) - np.asarray(f["origin"])) < dmin and \
                math.degrees(math.acos(float(np.clip(_dir(cam) @ _dir(f), -1, 1)))) < amin:
            return False
    return True


def scene_camera(xml):
    """The scene file's own camera (WL114C's view V0) as origin / target / up / fov."""
    sc = P.load_scene(xml)
    s = sc.sensors()[0]
    T = np.array(s.world_transform().matrix, dtype=np.float64).reshape(4, 4)
    o = T[:3, 3]
    fwd = T[:3, 2]
    up = T[:3, 1]
    fov = float(mi.traverse(s)["x_fov"][0]) if "x_fov" in mi.traverse(s).keys() else 50.0
    return {"origin": o.tolist(), "target": (o + fwd).tolist(), "up": up.tolist(), "fov_deg": fov}
