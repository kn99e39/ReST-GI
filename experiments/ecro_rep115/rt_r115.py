"""WL115 controlled-fixture (SSS, imported ECRO-CAR) scene adapter: translates native renderer quantities into the common
reconstruction contract. Nothing of the transport is changed; CarState / frame9 / frame9_dev are WL114's (rt_r114).

Ctx115(rt_r114.Ctx114).guide_pass_u: the WL114 guide statements (rt_r114.Ctx114.guide_pass: one deterministic primary-ray
pass on an n x n sub-pixel-centre lattice, fixed-order device reductions) with the per-sub-sample surface key buffer exposed:
  keys     (m, H, W) int32   surface key of each sub-sample: the Mitsuba shape index of the hit (0..8 in this fixture), -1 miss
  scf      (9, H, W)         SCF-9 of the keys (surf_r115; scene-independent; replaces WL114's 9 shape-coverage channels)
  normal, depth, valid_frac  unchanged WL114 statements
  alb, alb_std               unchanged WL114 material descriptor (evaluated lam_0 of the hit patch's material state)
  cover    (9, H, W)         WL114's shape-indexed coverage (only with cover=True: the M-fixed control and equality tests)
The key is a relational surface identity at the renderer's shape granularity (one mesh with one material assignment); it never
enters a network: only SCF-9 (equality statistics of keys) does.
"""
import numpy as np

import common_r115  # noqa: F401  (sys.path)
import rt_r114 as R4
import surf_r115 as SF

K = R4.K
dr, mi, F, U, PT = R4.dr, R4.mi, R4.F, R4.U, R4.PT
RES = R4.RES
CarState, sync, to_np = R4.CarState, R4.sync, R4.to_np


class Ctx115(R4.Ctx114):

    def guide_pass_u(self, cam, nsub, material=True, cover=False, scf=True, fused=True):
        """WL114 guide_pass statements (ids=False) + the surface key buffer and SCF-9. -> dict of torch GPU tensors."""
        import torch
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
        ray = mi.Ray3f(mi.Point3f(*[F(float(o[k])) for k in range(3)]), d)
        si = self.scene.ray_intersect(ray, mi.Bool(True))
        ok = si.is_valid()
        sid = dr.select(ok, U(self.shape_id(si)), U(15))
        nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
        lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
        for q, comp in enumerate((nn.x, nn.y, nn.z)):
            lanes[f"n{q}"] = dr.select(ok, comp, 0.)
        if material:
            pid, bn = self.patch_bin(si, dr.minimum(sid, U(8)), -ray.d)
            mid = dr.gather(U, self.PMATU, pid, ok)
            for c in range(3):
                lanes[f"a{c}"] = dr.select(ok, dr.gather(F, self.ALBF, mid * 3 + c, ok), 0.)
        keys_ = sorted(lanes)
        dr.eval([lanes[k] for k in keys_], sid)
        dr.sync_thread()
        L = {k: lanes[k].torch().view(m, RES, RES) for k in keys_}
        sidt = sid.torch().view(m, RES, RES)
        okb = L["ok"] > 0
        cnt = L["ok"].sum(0)
        w = cnt.clamp(min=1.0)
        g = {"normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w,
             "valid_frac": cnt / m}
        keys = torch.where(okb, sidt.to(torch.int32), torch.full_like(sidt, -1, dtype=torch.int32)).contiguous()
        g["keys"] = keys
        if cover:
            sl = sidt.long()
            g["cover"] = torch.stack([((sl == c) & okb).float().sum(0) for c in range(9)]) / m
        if scf:
            g["scf"] = SF.scf(keys, fused=fused)
        if material:
            alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
            g["alb"] = alb.sum(0) / w
            lum = (alb * torch.as_tensor(R4.C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
            mean_l = lum.sum(0) / w
            g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
        return g
