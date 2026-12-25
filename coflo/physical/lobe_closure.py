"""The lobe closure of the project's synthetic rooms as a physical response, recorded only as far as the scene uses it.

A material is one row of 69 numbers: the RGB weights lam [3, 8] of a diffuse base (column 0) and seven anisotropic GGX
lobes (columns 1..7), the lobes' roughness au, av [7] and normal reflectance f0 [7], the sampling probabilities pr [8]
of base and lobes, an entry factor s [3, 5] (piecewise linear in the cosine, knots KNOTS) and the index eta of the
layer above the base and the INNER lobes:

    f(wi, wo) cos = sum over outer lobes of lam_k g_k cos
                    + s(mu_i) s(mu_o) [lam_0 cos / pi + sum over inner lobes of lam_k g_k(wi', wo') cos / eta^2]

with wi', wo' the directions refracted into the layer. The values are those of the ER arm of the WL83 runtime
closure (experiments/fnto_compiled83/closure83_dr.py), term by term in its order.

What this module adds is what a pass records. Dr.Jit records every operation of a kernel in Python on every call, so
a response costs by its operations, not by its lanes. LobeMaterials therefore looks at the materials a scene uses
once: a lobe whose weight and probability are zero in all of them is not recorded (its terms are exact zeros), the
refraction is not recorded without an inner lobe, the entry factor not where it is one everywhere, and a number that
is the same in every used material is a constant of the kernel in place of a lookup by lane. The rest is looked up
when a term first needs it.
"""

import math

import drjit as dr
import mitsuba as mi
import numpy as np

INV_PI = 1.0 / math.pi
EPS = 1e-7
KNOTS = (0.0, 0.15, 0.4, 0.7, 1.0)
INNER = (3, 4, 5, 6)
LOBES = 7
# columns of a row
LAM, AU, AV, F0, PR, S, ETA = 0, 24, 31, 38, 45, 53, 68
IAU2, IAV2, DN, AU2, AV2 = 69, 76, 83, 90, 97           # derived: 1 / au^2, 1 / av^2, 1 / (pi au av), au^2, av^2
WIDTH = 104


class LobeMaterials:
    """Rows [M, 69] of materials; used: the rows a scene can meet (default: all)."""

    def __init__(self, states, used=None):
        rows = np.atleast_2d(np.asarray(states, np.float32)).astype(np.float64)
        if rows.shape[1] != 69:
            raise ValueError("a material row holds 69 numbers")
        au, av = rows[:, AU:AU + 7], rows[:, AV:AV + 7]
        table = np.concatenate([rows, 1 / au ** 2, 1 / av ** 2, INV_PI / (au * av), au ** 2, av ** 2], 1).astype(np.float32)
        self.count = table.shape[0]
        self.used = np.arange(self.count) if used is None else np.unique(np.asarray(used).astype(np.int64))
        sub = table[self.used]
        lam, pr = sub[:, LAM:LAM + 24].reshape(-1, 3, 8), sub[:, PR:PR + 8]
        self.lobes = tuple(k for k in range(LOBES) if (lam[:, :, k + 1] != 0).any() or (pr[:, k + 1] != 0).any())
        self.inner = any(k in INNER for k in self.lobes)
        self.entry = bool((sub[:, S:S + 15] != 1).any())
        self.flat = mi.Float(np.ascontiguousarray(table.T).ravel())
        # a column with one value in all used rows: that value as a literal of the kernel
        self.const = [mi.Float(float(sub[0, c])) if (sub[:, c] == sub[0, c]).all() else None for c in range(WIDTH)]

    def bind(self, material, active=True):
        """The response of lanes whose material is row ``material`` (mi.UInt32)."""
        return LobeResponse(self, material)


class LobeResponse:
    """sample / eval of coflo.scene's physical response, in the local shading frame."""

    def __init__(self, materials, material):
        self.m, self.material = materials, material
        self._columns = {}

    def _v(self, column):
        v = self._columns.get(column)
        if v is None:
            v = self.m.const[column]
            if v is None:
                v = dr.gather(mi.Float, self.m.flat, self.material + column * self.m.count)
            self._columns[column] = v
        return v

    def _lam(self, r):
        return mi.Color3f(self._v(LAM + r), self._v(LAM + 8 + r), self._v(LAM + 16 + r))

    def _entry(self, mu):
        out = []
        for c in range(3):
            v = mi.Float(self._v(S + c * 5))
            for j in range(4):
                t = dr.clamp((mu - KNOTS[j]) * (1.0 / (KNOTS[j + 1] - KNOTS[j])), 0.0, 1.0)
                v = v + (self._v(S + c * 5 + j + 1) - self._v(S + c * 5 + j)) * t
            out.append(v)
        return mi.Color3f(out[0], out[1], out[2])

    def _refracted(self, w):
        eta = self._v(ETA)
        ie = dr.rcp(eta)
        wz = dr.maximum(w.z, 0.0)
        return mi.Vector3f(w.x * ie, w.y * ie, dr.sqrt(dr.maximum(eta * eta - 1.0, 0.0) + wz * wz) * ie)

    def _lobe(self, k, wi, wo, want_eval, want_pdf):
        """g_k(wi, wo) and the visible-normal density of wo given wi, for directions of the upper hemisphere."""
        hs = wi + wo
        h = hs / dr.maximum(dr.norm(hs), 1e-6)
        ci, co = dr.maximum(wi.z, 0.0), dr.maximum(wo.z, 0.0)
        den = h.x * h.x * self._v(IAU2 + k) + h.y * h.y * self._v(IAV2 + k) + h.z * h.z
        D = self._v(DN + k) * dr.rcp(den * den)
        si = dr.sqrt(ci * ci + self._v(AU2 + k) * wi.x * wi.x + self._v(AV2 + k) * wi.y * wi.y)
        g = p = None
        if want_eval:
            so = dr.sqrt(co * co + self._v(AU2 + k) * wo.x * wo.x + self._v(AV2 + k) * wo.y * wo.y)
            m1 = 1.0 - dr.clamp(dr.dot(wi, h), 0.0, 1.0)
            m2 = m1 * m1
            F = self._v(F0 + k) + (1.0 - self._v(F0 + k)) * (m2 * m2 * m1)
            g = F * D * dr.rcp(dr.maximum(2.0 * (co * si + ci * so), 1e-30))
        if want_pdf:
            p = D * dr.rcp(dr.maximum(2.0 * (ci + si), 1e-30))
        return g, p

    def _eval_pdf(self, wi, wo, active=True, want_pdf=True, want_eval=True):
        m = self.m
        ci, co = wi.z, wo.z
        valid = mi.Bool(active) & (ci > EPS) & (co > EPS) & (dr.norm(wi + wo) > 1e-6)
        co_ = dr.maximum(co, 0.0)
        lamb = co_ * INV_PI
        f_out, f_in = mi.Color3f(0.0), mi.Color3f(0.0)
        pdf = self._v(PR) * lamb if want_pdf else None
        if m.inner:
            wi_r, wo_r = self._refracted(wi), self._refracted(wo)
            ie2 = dr.rcp(self._v(ETA) * self._v(ETA))
            jac = co_ * ie2 * dr.rcp(dr.maximum(wo_r.z, 1e-30))
        for k in m.lobes:
            refr = k in INNER
            g, p = self._lobe(k, wi_r if refr else wi, wo_r if refr else wo, want_eval, want_pdf)
            if want_eval:
                term = self._lam(k + 1) * (g * co_ * (ie2 if refr else 1.0))
                if refr:
                    f_in += term
                else:
                    f_out += term
            if want_pdf:
                pdf += self._v(PR + k + 1) * (p * jac if refr else p)
        f = None
        if want_eval:
            under = f_in + self._lam(0) * lamb
            if m.entry:
                under = self._entry(ci) * self._entry(co) * under
            f = dr.select(valid, f_out + under, 0.0)
        if want_pdf:
            pdf = dr.select(valid, pdf, 0.0)
        return f, pdf

    def eval(self, wi, wo, active, importance=False):
        """f(wi, wo) cos(theta_o); the closure is reciprocal, so the mode does not matter."""
        return self._eval_pdf(wi, wo, active, want_pdf=False)[0]

    def sample(self, wi, u1, u2, active, importance=False):
        """(wo, density, f cos / density, valid): the base or one lobe by its probability, then a direction of it."""
        m = self.m
        active = mi.Bool(active) & (wi.z > EPS)
        wo = mi.warp.square_to_cosine_hemisphere(u2)
        ok_exit = mi.Bool(True)
        if m.lobes:
            sel = mi.UInt32(0)
            acc = mi.Float(self._v(PR))
            for k in m.lobes:                               # a lobe left out has probability zero: acc stays
                sel = dr.select(u1 >= acc, mi.UInt32(k + 1), sel)
                acc = acc + self._v(PR + k + 1)
            au, av = mi.Float(1.0), mi.Float(1.0)
            for k in m.lobes:
                chosen = dr.eq(sel, k + 1)
                au = dr.select(chosen, self._v(AU + k), au)
                av = dr.select(chosen, self._v(AV + k), av)
            refr = sel >= 4 if m.inner else mi.Bool(False)  # columns 4..7 are the inner lobes
            wb = dr.select(refr, self._refracted(wi), wi) if m.inner else wi
            wis = dr.normalize(mi.Vector3f(au * wb.x, av * wb.y, wb.z))
            phi = 2.0 * math.pi * u2.x
            z = (1.0 - u2.y) * (1.0 + wis.z) - wis.z
            st = dr.sqrt(dr.clamp(1.0 - z * z, 0.0, 1.0))
            sp, cp = dr.sincos(phi)
            hs = mi.Vector3f(st * cp, st * sp, z) + wis
            h = dr.normalize(mi.Vector3f(au * hs.x, av * hs.y, dr.maximum(hs.z, 0.0)))
            wr = 2.0 * dr.dot(wb, h) * h - wb
            if m.inner:
                eta = self._v(ETA)
                tx, ty = wr.x * eta, wr.y * eta
                r2 = tx * tx + ty * ty
                ok_exit = ~refr | ((r2 < 1.0) & (wr.z > 0.0))
                wr = dr.select(refr, mi.Vector3f(tx, ty, dr.sqrt(dr.maximum(1.0 - r2, 0.0))), wr)
            wo = dr.select(dr.eq(sel, 0), wo, wr)
        f, pdf = self._eval_pdf(wi, wo, active)
        valid = active & ok_exit & (wo.z > EPS) & (pdf > 0)
        w = dr.select(valid, f / dr.select(valid, pdf, 1.0), 0.0)
        return wo, dr.select(valid, pdf, 0.0), mi.Color3f(w), valid & (wo.z > 1e-7) & dr.all(dr.isfinite(w))
