"""WL117 development feasibility checks on the current runtime (Mitsuba 3.9.1 / Dr.Jit 1.5.0; development only, never evidence).

sss : (1) camera given to a frozen program as explicit Dr.Jit inputs (cam basis arrays) reproduces the eager pt86.gen_rays statements
      (camera F0_V0, then replayed with F0_H1: no stale camera); (2) the recording count stays 1 across cameras.
lr3 : a Mitsuba perspective sensor passed as a frozen-function input: rays of camera A then camera B against eager sample_ray.
"""
import os
import sys
import time

import numpy as np


def sss():
    import common_r117 as C  # noqa: F401
    import rt117_rep as RP
    dr, mi, F, U, PT = RP.dr, RP.mi, RP.F, RP.U, RP.PT
    import core113 as K
    V = K.views()
    camA, camB = dict(V["F0_V0"]["cam"]), dict(V["F0_H1"]["cam"])

    def cv_of(cam):
        o, fwd, right, up, s = PT.cam_basis(cam)
        return {"o": [F(float(x)) for x in o], "fwd": [F(float(x)) for x in fwd], "right": [F(float(x)) for x in right],
                "up": [F(float(x)) for x in up], "s": F(float(s))}

    def rays_cv(cv, sd):
        res, b = 512, 1
        n = res * res
        rng = mi.PCG32(size=n * b, initstate=sd, initseq=mi.UInt64(0))
        lane = dr.arange(U, n * b)
        pix = lane % n
        ii, jj = pix // res, pix % res
        jx, jy = rng.next_float32(), rng.next_float32()
        x = (F(jj) + jx) * (2.0 / res) - 1.0
        y = 1.0 - (F(ii) + jy) * (2.0 / res)
        d = dr.normalize(mi.Vector3f(*[cv["fwd"][k] + cv["s"] * x * cv["right"][k] + cv["s"] * y * cv["up"][k] for k in range(3)]))
        return d.x, d.y, d.z

    def rays_eager(cam, sd):
        rng = mi.PCG32(size=512 * 512, initstate=sd, initseq=mi.UInt64(0))
        ray, pix = PT.gen_rays(cam, 512, 1, rng)
        return ray.d.x, ray.d.y, ray.d.z
    fz = dr.freeze(rays_cv)
    out = {}
    nrec = []
    for name, cam in (("A", camA), ("B", camB), ("A2", camA), ("B2", camB), ("A3", camA)):
        sd = dr.opaque(mi.UInt64, 1234567)
        a = fz(cv_of(cam), sd)
        e = rays_eager(cam, dr.opaque(mi.UInt64, 1234567))
        dr.eval(a, e)
        da = [np.asarray(x) for x in a]
        de = [np.asarray(x) for x in e]
        out[name] = {"bitwise": all(np.array_equal(p, q) for p, q in zip(da, de)), "maxabs": float(max(np.abs(p - q).max() for p, q in zip(da, de)))}
        nrec.append(getattr(fz, "n_recordings", None))
    out["n_recordings_after_each_call"] = nrec
    print("SSS_CAMERA_INPUT", out, flush=True)


def lr3():
    import common_r117 as C  # noqa: F401
    import rt117_lr3 as RL
    mi, dr, F, U = RL.mi, RL.dr, RL.F, RL.U
    import views_r115 as VW
    import lr3_r115 as A
    V = VW.load("lr3")
    res = (640, 360)
    scene = RL.P.load_scene(RL.XML, res, optimize=False)
    sA, sB = A.sensor(V["LD00"]["cam"], res), A.sensor(V["LD01"]["cam"], res)

    def rays(scene, sens, sd):
        W, H = res
        n = W * H
        rng = mi.PCG32(size=n, initstate=sd, initseq=mi.UInt64(0))
        pix = dr.arange(U, n)
        pos = mi.Point2f((F(pix % W) + rng.next_float32()) / W, (F(pix // W) + rng.next_float32()) / H)
        ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
        si = scene.ray_intersect(mi.Ray3f(ray), mi.Bool(True))
        return ray.d.x, ray.d.y, si.t
    out = {}
    try:
        fz = dr.freeze(rays)
        seq = [("A", sA), ("B", sB), ("A2", sA), ("B2", sB), ("A3", sA), ("B3", sB), ("A4", sA)]
        nrec = []
        for name, s_ in seq:
            f_ = fz(scene, s_, dr.opaque(mi.UInt64, 4242))
            e_ = rays(scene, s_, dr.opaque(mi.UInt64, 4242))
            dr.eval(f_, e_)
            df, de = [np.asarray(x) for x in f_], [np.asarray(x) for x in e_]
            out[name] = {"bitwise": all(np.array_equal(np.nan_to_num(p, posinf=1e30), np.nan_to_num(q, posinf=1e30)) for p, q in zip(df, de)),
                         "maxabs_dir": float(max(np.abs(p - q).max() for p, q in zip(df[:2], de[:2])))}
            nrec.append(getattr(fz, "n_recordings", None))
        out["n_recordings_after_each_call"] = nrec
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:400]
    print("LR3_SENSOR_INPUT", out, flush=True)


if __name__ == "__main__":
    t0 = time.time()
    {"sss": sss, "lr3": lr3}[sys.argv[1]]()
    print("DEVFEAS_DONE", sys.argv[1], round(time.time() - t0, 1), flush=True)
    sys.stdout.flush()
    os._exit(0)
