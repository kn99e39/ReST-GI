"""The lobe closure as a physical response (coflo.physical.lobe_closure): its values against the formula in double
precision, what it leaves out against the same rows with nothing left out, and its samples against its values."""
import math
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.physical import lobe_closure as LC
from coflo.physical.lobe_closure import LobeMaterials


def rows():
    """0, 1: diffuse; 2: one outer lobe; 3: outer and inner lobes under a layer with an entry factor."""
    r = np.zeros((4, 69), np.float32)
    r[:, 24:38] = .3                                    # roughness of lobes without weight: any finite value
    r[:, 53:68] = 1.
    r[:, 68] = 1.
    for i, base in enumerate(([.55, .55, .55], [.9, .6, .3])):
        r[i, [0, 8, 16]] = base
        r[i, 45] = 1.
    r[2, [0, 8, 16]] = [.2, .3, .1]
    r[2, [2, 10, 18]] = [.6, .5, .4]                    # lobe 1 (outer)
    r[2, 24 + 1], r[2, 31 + 1], r[2, 38 + 1] = .25, .4, .04
    r[2, 45], r[2, 45 + 2] = .4, .6
    r[3, [0, 8, 16]] = [.3, .1, .2]
    r[3, [1, 9, 17]] = [.2, .2, .2]                     # lobe 0 (outer)
    r[3, [5, 13, 21]] = [.3, .5, .2]                    # lobe 4 (inner)
    r[3, [7, 15, 23]] = [.1, .1, .3]                    # lobe 6 (inner)
    r[3, 24:31] = [.12, .3, .3, .3, .35, .3, .6]
    r[3, 31:38] = [.2, .3, .3, .3, .25, .3, .6]
    r[3, 38:45] = [.05, 0, 0, 0, .3, 0, .1]
    r[3, 45:53] = [.25, .25, 0, 0, 0, .3, 0, .2]
    r[3, 53:68] = np.tile([.6, .8, .9, .95, 1.], 3) * np.repeat([1., .9, .8], 5)
    r[3, 68] = 1.45
    return r


def reference(row, wi, wo):
    """f(wi, wo) cos of one row, float64 [n, 3]."""
    row = row.astype(np.float64)
    lam, au, av, f0, s, eta = row[:24].reshape(3, 8), row[24:31], row[31:38], row[38:45], row[53:68].reshape(3, 5), row[68]

    def refracted(w):
        return np.stack([w[:, 0] / eta, w[:, 1] / eta, np.sqrt(1 - (w[:, 0] ** 2 + w[:, 1] ** 2) / eta ** 2)], 1)

    def lobe(k, a, b):
        h = a + b
        h = h / np.linalg.norm(h, axis=1, keepdims=True)
        d = 1 / (math.pi * au[k] * av[k] * (h[:, 0] ** 2 / au[k] ** 2 + h[:, 1] ** 2 / av[k] ** 2 + h[:, 2] ** 2) ** 2)
        length = lambda w: np.sqrt(w[:, 2] ** 2 + (au[k] * w[:, 0]) ** 2 + (av[k] * w[:, 1]) ** 2)
        fresnel = f0[k] + (1 - f0[k]) * (1 - np.clip((a * h).sum(1), 0, 1)) ** 5
        return fresnel * d / (2 * (b[:, 2] * length(a) + a[:, 2] * length(b)))

    entry = lambda mu: np.stack([np.interp(mu, LC.KNOTS, s[c]) for c in range(3)], 1)
    co = wo[:, 2:3]
    outer = sum(lam[:, k + 1][None] * lobe(k, wi, wo)[:, None] * co for k in range(7) if k not in LC.INNER)
    inner = sum(lam[:, k + 1][None] * lobe(k, refracted(wi), refracted(wo))[:, None] * co / eta ** 2 for k in LC.INNER)
    return outer + entry(wi[:, 2]) * entry(wo[:, 2]) * (lam[:, 0][None] * co / math.pi + inner)


def directions(n, seed):
    g = np.random.default_rng(seed)
    z = g.uniform(.05, 1., n)
    phi = g.uniform(0, 2 * math.pi, n)
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def vec(a):
    return mi.Vector3f(*[mi.Float(np.ascontiguousarray(a[:, k], dtype=np.float32)) for k in range(3)])


def rgb(c):
    return np.stack([np.asarray(c[k]) for k in range(3)], 1).astype(np.float64)


class LobeClosure(unittest.TestCase):
    def test_values_are_those_of_the_formula(self):
        table = rows()
        n = 20000
        wi, wo = directions(n, 1), directions(n, 2)
        material = np.arange(n) % 4
        got = rgb(LobeMaterials(table).bind(mi.UInt32(material.astype(np.uint32))).eval(vec(wi), vec(wo), mi.Bool(True)))
        for m in range(4):
            pick = material == m
            want = reference(table[m], wi[pick].astype(np.float32).astype(np.float64), wo[pick].astype(np.float32).astype(np.float64))
            self.assertLess(np.abs(got[pick] - want).max(), 2e-4 * max(1., want.max()), f"material {m}")
        below = wo.copy()
        below[:, 2] *= -1
        dark = rgb(LobeMaterials(table).bind(mi.UInt32(material.astype(np.uint32))).eval(vec(wi), vec(below), mi.Bool(True)))
        self.assertEqual(float(np.abs(dark).max()), 0.)

    def test_what_is_left_out_changes_no_value(self):
        table = rows()
        n = 20000
        wi, wo = vec(directions(n, 3)), vec(directions(n, 4))
        u1 = mi.Float(np.random.default_rng(5).uniform(0, 1, n).astype(np.float32))
        u2 = mi.Point2f(*[mi.Float(np.random.default_rng(6 + k).uniform(0, 1, n).astype(np.float32)) for k in range(2)])
        full = LobeMaterials(table)
        self.assertEqual(full.lobes, (0, 1, 4, 6))
        self.assertTrue(full.inner and full.entry)
        for used, lobes, inner, entry in (((0, 1), (), False, False), ((0, 2), (1,), False, False), ((1,), (), False, False)):
            part = LobeMaterials(table, used=used)
            self.assertEqual((part.lobes, part.inner, part.entry), (lobes, inner, entry))
            material = mi.UInt32(np.asarray(used, np.uint32)[np.arange(n) % len(used)])
            a, b = part.bind(material), full.bind(material)
            # a material without lobes: bit for bit; with lobes the kernel fuses its sums in another order (last bit)
            same = np.array_equal if not lobes else lambda x, y: np.allclose(x, y, rtol=2e-6, atol=1e-7)
            self.assertTrue(same(rgb(a.eval(wi, wo, mi.Bool(True))), rgb(b.eval(wi, wo, mi.Bool(True)))))
            sa, sb = a.sample(wi, u1, u2, mi.Bool(True)), b.sample(wi, u1, u2, mi.Bool(True))
            self.assertTrue(np.array_equal(np.asarray(sa[3]), np.asarray(sb[3])))
            self.assertTrue(np.array_equal(rgb(sa[0]), rgb(sb[0])))
            self.assertTrue(same(np.asarray(sa[1]), np.asarray(sb[1])))
            self.assertTrue(same(rgb(sa[2]), rgb(sb[2])))
        one = LobeMaterials(table, used=(1,))                 # one material: every number of it is a literal
        self.assertTrue(all(c is not None for c in one.const))
        self.assertIsNone(LobeMaterials(table, used=(0, 1)).const[0])

    def test_samples_carry_the_value_over_their_density(self):
        table = rows()
        n = 400000
        g = np.random.default_rng(9)
        for m in range(4):
            response = LobeMaterials(table).bind(mi.UInt32(np.full(n, m, np.uint32)))
            wi = np.tile(np.array([[.5, .2, math.sqrt(1 - .29)]]), (n, 1))
            u1 = mi.Float(g.uniform(0, 1, n).astype(np.float32))
            u2 = mi.Point2f(mi.Float(g.uniform(0, 1, n).astype(np.float32)), mi.Float(g.uniform(0, 1, n).astype(np.float32)))
            wo, pdf, weight, valid = response.sample(vec(wi), u1, u2, mi.Bool(True))
            value = rgb(response.eval(vec(wi), wo, valid))
            ok = np.asarray(valid)
            pdf, weight = np.asarray(pdf).astype(np.float64), rgb(weight)
            self.assertLess(np.abs(weight[ok] * pdf[ok, None] - value[ok]).max(), 1e-4 * max(1., value.max()))
            self.assertEqual(float(np.abs(weight[~ok]).max()) if (~ok).any() else 0., 0.)
            # the mean weight is the integral of the value over the hemisphere
            k = 400
            mu = (np.arange(k) + .5) / k
            phi = (np.arange(2 * k) + .5) / (2 * k) * 2 * math.pi
            mu, phi = [x.ravel() for x in np.meshgrid(mu, phi, indexing="ij")]
            r = np.sqrt(1 - mu * mu)
            out = np.stack([r * np.cos(phi), r * np.sin(phi), mu], 1)
            whole = reference(table[m], np.tile(wi[:1], (len(out), 1)), out).mean(0) * 2 * math.pi
            self.assertLess(np.abs(weight.mean(0) - whole).max(), .02 * max(whole.max(), .1), f"material {m}")


if __name__ == "__main__":
    unittest.main()
