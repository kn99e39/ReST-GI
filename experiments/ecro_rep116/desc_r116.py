"""WL116 controlled-fixture (SSS, ECRO-CAR) read-only transport-descriptor pass.

Ctx116(rt_r115.Ctx115).desc_pass: one deterministic primary-ray pass on the existing n x n sub-pixel-centre lattice (the
WL114 / WL115 guide lattice; no random number, no light sampling, no reference). Per sub-sample (m, H, W):
  ok, front     primary hit / camera-facing hit (the radiance estimator's event-1 validity)
  key           Mitsuba shape index of the hit (-1 miss): the SCF-9 surface key
  pid, cell, bin  ECRO storage addresses of the event-1 query (patch, CAR cell of the 'pc' readout, direction bin toward the
                camera). Addresses are diagnostics only (seam classification); never a reconstruction input.
  <name>        per rep in `reps`: the representation's value at the event-1 query, rep(pid, cell(x), bin(omega_cam)) (RGB) =
                the learned outgoing radiance of events >= 2 at the primary vertex toward the camera ('R1', WL112 E1; the
                native CAR readout statements Ctx115.lookup with the camera-event-1 capture of Ctx113.prefix2c), 0 if not front
  rho           lam_0 of the patch's material state (the material the table was learned with; WL114 descriptor statements)
  edir          (with lights) generic BSDF-free direct irradiance at the hit: sum over the fixture's point lights of
                V(x, l) I_l max(n . l, 0) / d^2 with the contact-valid shadow-ray spawn (Ctx112.spawn_to) and a plain ray
                test (no transmission through the SSS sphere). Conventional renderer information; no ECRO quantity.
Nothing of the radiance estimator, the tables or the random-number streams is touched (no rng is created here).
"""
import numpy as np

import common_r116 as C
import rt_r115 as R5

R4 = R5.R4
K = R4.K
dr, mi, F, U, PT = R4.dr, R4.mi, R4.F, R4.U, R4.PT
NB = R4.NB
RES = R4.RES


class Ctx116(R5.Ctx115):

    def lattice_rays(self, cam, nsub):
        o, fwd, right, up, s = PT.cam_basis(cam)
        n = RES * RES
        m = nsub * nsub
        lane = dr.arange(U, n * m)
        pix = lane % n
        sub = lane // n
        ii, jj = pix // RES, pix % RES
        jx = (F(sub % nsub) + 0.5) / nsub
        jy = (F(sub // nsub) + 0.5) / nsub
        x = (F(jj) + jx) * (2.0 / RES) - 1.0
        y = 1.0 - (F(ii) + jy) * (2.0 / RES)
        d = dr.normalize(mi.Vector3f(*[float(fwd[k]) + s * x * float(right[k]) + s * y * float(up[k]) for k in range(3)]))
        return mi.Ray3f(mi.Point3f(*[F(float(o[k])) for k in range(3)]), d), m

    def desc_pass(self, cam, nsub, reps, lights=None, addr_rep=None):
        """-> dict of torch (m, H, W) tensors (float32 / int64). reps: {name: 'pc' rep}; addr_rep: the rep whose Kp / off define
        the CAR cell address (default: the first rep)."""
        ray, m = self.lattice_rays(cam, nsub)
        d = ray.d
        si = self.scene.ray_intersect(ray, mi.Bool(True))
        ok = si.is_valid()
        sid = dr.select(ok, U(self.shape_id(si)), U(15))
        nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
        pid, bn = self.patch_bin(si, dr.minimum(sid, U(8)), -d)
        wi = si.to_local(-d)
        front = ok & (wi.z > 1e-6)
        a, b = self.subcoord(si, pid)
        cap1 = {"pid": pid, "bin": bn, "a": a, "b": b, "w": mi.Vector3f(-d), "act": front}
        lanes = {"ok": dr.select(ok, F(1.), F(0.)), "front": dr.select(front, F(1.), F(0.))}
        for name, rep in reps.items():
            v = self.lookup(rep, cap1)
            for c in range(3):
                lanes[f"{name}{c}"] = dr.select(front, v[c], 0.)
        mid = dr.gather(U, self.PMATU, pid, ok)
        for c in range(3):
            lanes[f"rho{c}"] = dr.select(ok, dr.gather(F, self.ALBF, mid * 3 + c, ok), 0.)
        if lights is not None:
            E = [F(0.), F(0.), F(0.)]
            for l in range(lights.n):
                dl = lights.pos[l] - si.p
                d2 = dr.squared_norm(dl)
                wl = dl / dr.maximum(dr.sqrt(d2), 1e-12)
                cosv = dr.dot(nn, wl)
                on = ok & (cosv > 1e-6) & (dr.dot(-wl, lights.axis[l]) > lights.cc[l])
                sray, sing = self.spawn_to(si, lights.pos[l])
                on = on & ~sing
                vis = on & ~self.scene.ray_test(sray, on)
                g = dr.select(vis, cosv / dr.maximum(d2, 1e-12), 0.)
                for c, ch in enumerate((lights.rgb[l].x, lights.rgb[l].y, lights.rgb[l].z)):
                    E[c] = E[c] + g * ch
            for c in range(3):
                lanes[f"edir{c}"] = E[c]
        ar = addr_rep if addr_rep is not None else next(iter(reps.values()))
        Kp = dr.gather(U, ar["Kp"], pid, ok)
        off = dr.gather(U, ar["off"], pid, ok)
        cell = off // NB + self.sub_k(a, b, Kp)
        big = U(2 ** 31)
        ints = {"key": sid, "pid": dr.select(ok, pid, big), "cell": dr.select(ok, cell, big), "bin": dr.select(ok, bn, big)}
        keys_ = sorted(lanes)
        dr.eval([lanes[k] for k in keys_], [ints[k] for k in sorted(ints)])
        dr.sync_thread()
        out = {k: lanes[k].torch().view(m, RES, RES).float() for k in keys_}
        for k, v in ints.items():
            t = v.torch().view(m, RES, RES).long()
            if k == "key":
                t = t.masked_fill(out["ok"] <= 0, -1)
            else:
                t = t.masked_fill(out["ok"] <= 0, -1)
            out[k] = t
        dr.flush_malloc_cache()
        return out


def rgb(dsc, name):
    import torch
    return torch.stack([dsc[f"{name}{c}"] for c in range(3)], 1)          # (m, 3, H, W)


class Ctx116X(Ctx116):
    """Online acquisition: the WL115 guide pass (rt_r115.Ctx115.guide_pass_u statements) with the TCK descriptor computed from
    the same primary hits in the same pass (no second ray pass): R1 / R1D add the event-1 query and one table gather per
    sub-sample; edir adds one shadow ray per light per sub-sample. Used for timing and checked against desc_pass + guide_pass_u
    (guides bitwise, descriptor field bitwise)."""

    def guide_pass_x(self, cam, nsub, xnames, rep=None, lights=None, fused=True):
        """xnames: tuple of descriptors ('edir', 'R1' / 'R1D'); g['x'] = recon_r116.stack_fields of their fields in order."""
        import torch
        import recon_r116 as R6
        import surf_r115 as SF
        ray, m = self.lattice_rays(cam, nsub)
        d = ray.d
        si = self.scene.ray_intersect(ray, mi.Bool(True))
        ok = si.is_valid()
        sid = dr.select(ok, U(self.shape_id(si)), U(15))
        nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
        lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
        for q, comp in enumerate((nn.x, nn.y, nn.z)):
            lanes[f"n{q}"] = dr.select(ok, comp, 0.)
        pid, bn = self.patch_bin(si, dr.minimum(sid, U(8)), -d)
        mid = dr.gather(U, self.PMATU, pid, ok)
        for c in range(3):
            lanes[f"a{c}"] = dr.select(ok, dr.gather(F, self.ALBF, mid * 3 + c, ok), 0.)
        if any(x in ("R1", "R1D") for x in xnames):
            wi = si.to_local(-d)
            front = ok & (wi.z > 1e-6)
            a, b = self.subcoord(si, pid)
            v = self.lookup(rep, {"pid": pid, "bin": bn, "a": a, "b": b, "w": mi.Vector3f(-d), "act": front})
            lanes["rw"] = dr.select(front, F(1.), F(0.))
            for c in range(3):
                lanes[f"r{c}"] = dr.select(front, v[c], 0.)
        if "edir" in xnames:
            E = [F(0.), F(0.), F(0.)]
            for l in range(lights.n):
                dl = lights.pos[l] - si.p
                d2 = dr.squared_norm(dl)
                wl = dl / dr.maximum(dr.sqrt(d2), 1e-12)
                cosv = dr.dot(nn, wl)
                on = ok & (cosv > 1e-6) & (dr.dot(-wl, lights.axis[l]) > lights.cc[l])
                sray, sing = self.spawn_to(si, lights.pos[l])
                on = on & ~sing
                vis = on & ~self.scene.ray_test(sray, on)
                g_ = dr.select(vis, cosv / dr.maximum(d2, 1e-12), 0.)
                for c, ch in enumerate((lights.rgb[l].x, lights.rgb[l].y, lights.rgb[l].z)):
                    E[c] = E[c] + g_ * ch
            for c in range(3):
                lanes[f"e{c}"] = E[c]
        keys_ = sorted(lanes)
        dr.eval([lanes[k] for k in keys_], sid)
        dr.sync_thread()
        L = {k: lanes[k].torch().view(m, RES, RES) for k in keys_}
        sidt = sid.torch().view(m, RES, RES)
        okb = L["ok"] > 0
        cnt = L["ok"].sum(0)
        w = cnt.clamp(min=1.0)
        g = {"normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
        keys = torch.where(okb, sidt.to(torch.int32), torch.full_like(sidt, -1, dtype=torch.int32)).contiguous()
        g["keys"] = keys
        g["scf"] = SF.scf(keys, fused=fused)
        alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
        g["alb"] = alb.sum(0) / w
        lum = (alb * torch.as_tensor(C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
        mean_l = lum.sum(0) / w
        g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
        if xnames:
            fl = []
            for x in xnames:
                if x == "edir":
                    fl.append(R6.field(torch.stack([L[f"e{c}"] for c in range(3)], 1), L["ok"], C.LUMA))
                else:
                    fl.append(R6.field(torch.stack([L[f"r{c}"] for c in range(3)], 1), L["rw"], C.LUMA))
            g["x"] = R6.stack_fields(fl)
        return g
