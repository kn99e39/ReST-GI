"""The loss over every patch (global_training.bin_loss): the same fluxes, loss and gradient as the states' node sums give (CPU)."""

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

try:                                    # the training module imports the Mitsuba bridge; nothing here traces a ray
    import mitsuba as mi
    if mi.variant() is None:
        mi.set_variant("cuda_ad_rgb" if torch.cuda.is_available() else "llvm_ad_rgb")
    HAVE_MITSUBA = True
except Exception:  # pragma: no cover
    HAVE_MITSUBA = False

from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.layout import StateLayout
from coflo.transport.operator import LayoutSpatial, OperatorStore, RotationOperator, SpatialWeights


def scaled(t, s):
    return ((s, 0, 0, t[0]), (0, s, 0, t[1]), (0, 0, s, t[2]), (0, 0, 0, 1))


def two_materials(car, border):
    """Material groups of the carrier's surfaces; the floor has a second one on a part of every patch, `border` surfaces have none."""
    def group_scale(patch, q):
        group = car.patch_surface[patch].clone()
        group = torch.where((group == 0) & (q[:, 0] + .3 * q[:, 1] > .7), torch.full_like(group, 5), group)
        for s in border:
            group = torch.where(car.patch_surface[patch] == s, torch.full_like(group, -1), group)
        return group, torch.stack((.3 + .5 * q[:, 0], .8 * q[:, 1] + .1, torch.full_like(q[:, 0], .6)), 1)
    return group_scale


@unittest.skipUnless(HAVE_MITSUBA, "Mitsuba is required by the training module")
class EveryPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from coflo.training import global_training
        from coflo.transport.generator import GlobalGenerator, PatchGeometry
        cls.GT, cls.Generator, cls.Geometry = global_training, GlobalGenerator, PatchGeometry

    def geometry(self, car):
        gen = torch.Generator().manual_seed(2)
        F = torch.rand((car.NP, car.NP), generator=gen)
        return self.Geometry(car, F / F.sum(1, keepdim=True), torch.rand(car.NP, generator=gen), torch.rand((car.NP, 16), generator=gen), ((0., 0., .5), 2.))

    def model(self, seed=3, by_place=False):
        torch.manual_seed(seed)
        m = self.Generator(token=32, K=4, RHO=6, R_out=4, bin_embed=5, by_place=by_place)
        with torch.no_grad():
            m.node_modes.mul_(1. if by_place else 8.)           # modes that differ from node to node
        m.scale_ready.fill_(True)
        return m

    def layout_record(self, border=False, host=False):
        """A state layout of several lattices with random operators, weights and targets; border: the ball is a domain boundary."""
        GT = self.GT
        car = SurfaceCarrier([SurfaceSpec("floor", "rect", scaled((0, 0, 0), 1.0), .7), SurfaceSpec("box", "box", scaled((0, 0, 1), .3), .3),
                              SurfaceSpec("ball", "sphere", scaled((1, 1, .5), .4), .8)], device="cpu")
        gen = torch.Generator().manual_seed(7)
        groups = [(g, torch.nonzero(car.patch_surface == g)[:, 0]) for g in range(3)] + [(5, torch.nonzero(car.patch_surface == 0)[:, 0])]
        ball = groups[2][1]
        layout = StateLayout.from_groups(car, groups, {0: (3, 5), 1: (2, 2), 2: (5, 3), 5: (2, 3)}, patch_size=.7, fixed=ball if border else None)
        spatial = LayoutSpatial(layout, two_materials(car, [2] if border else []), per_node=16, seed=1)
        ops, z = {}, layout.sizes()
        for g, patches, W, s_in, s_out in spatial.blocks:
            for a_in, a_out in torch.unique(z[patches][:, [1, 3]], dim=0).tolist():
                if g >= 0 and (g, a_in, a_out) not in ops:
                    ops[g, a_in, a_out] = torch.rand((3, car.NB * a_out ** 2, car.NB * a_in ** 2), generator=gen) / (car.NB * a_out ** 2)
        light = lambda n: torch.logspace(-2, 1, n)[torch.randperm(n, generator=gen)][:, None, None, None]
        blocks = [(light(len(at)) * torch.rand((len(at), car.NB, size[0] ** 2 * size[1] ** 2, 3), generator=gen)).to(torch.float16)
                  for size, at in ((s, torch.nonzero(layout.outgoing.cls == k)[:, 0]) for k, s in enumerate(layout.outgoing.sizes))]
        total = torch.zeros(car.NP, 3, dtype=torch.float64)
        for k, b in enumerate(blocks):
            at = torch.nonzero(layout.outgoing.cls == k)[:, 0]
            total[at] = b.double().sum(dim=(1, 2))[layout.outgoing.local[at]]
        unit, nodes = .5, (layout.outgoing.per() * car.NB)[:, None]
        rest = .05 * total.mean(0, keepdim=True)
        d = dict(geometry=self.geometry(car).to_dict(), layout=layout, spatial=spatial, moments=torch.rand((car.NP, car.NB, 5, 3), generator=gen),
                 target=blocks, unit=unit, den=((total + rest) / nodes * unit).float(), base=(rest / nodes * unit).float(), info={})
        if border:
            t = (light(len(ball)) * torch.rand((len(ball), car.NB, 7 ** 4, 3), generator=gen)).to(torch.float16)
            mean = t.float().mean(dim=(1, 2), keepdim=True) * .25
            d["boundary"] = dict(patches=ball, target=t, unit=.25, den=mean + .02, base=torch.full_like(mean, .02))
        record = GT.Record(d, device="cpu")
        return (record.keep_on_host() if host else record), ops

    def dense_record(self):
        GT = self.GT
        car = SurfaceCarrier([SurfaceSpec("floor", "rect", scaled((0, 0, 0), 1.0), 1.), SurfaceSpec("wall", "rect", scaled((0, 0, 1), .5), 1.)], device="cpu")
        gen = torch.Generator().manual_seed(9)
        spatial = SpatialWeights(car, 7, 5, two_materials(car, []), per_node=16, seed=1)
        ops = {g: torch.rand((3, car.NB * 9, car.NB * 49), generator=gen) / (car.NB * 9) for g in spatial.groups}
        target = torch.rand((car.NP, car.NB, 25 * 9, 3), generator=gen)
        mean = target.mean(dim=(1, 2), keepdim=True)
        base = .05 * mean.mean(0, keepdim=True)
        return GT.Record(dict(geometry=self.geometry(car).to_dict(), spatial=spatial.groups, moments=torch.rand((car.NP, car.NB, 5, 3), generator=gen),
                              target=target.to(torch.float16), den=mean + base, base=base, info={}), device="cpu"), ops

    def node_sums(self, model, record, ops, places=False):
        """(prediction, target) per direction bin from the states of all patches, node by node (differentiable); places: per place node."""
        GT, at = self.GT, torch.arange(record.geo.P)
        if record.boundary is not None:
            blocks = [b[:3] for b in GT.boundary_blocks(model, record, ops, at)]
        elif record.layout is not None:
            blocks = [(at[rows], pred, record.block_rows(k, local)) for rows, pred, k, local in GT.predict_blocks(model, record, ops, at)]
        else:
            blocks = [(at, GT.predict_rows(model, record, ops, at), record.rows(at))]
        nodes = GT.place_nodes(record)
        x, y = (torch.zeros(record.geo.P, int(nodes.max()) if places else record.geo.NB, 3) for _ in range(2))

        def sums(v, n):
            if not places:
                return v.sum(2)
            v = v.reshape(len(v), record.geo.NB, n, -1, 3).sum((1, 3))
            return torch.cat([v, v.new_zeros(len(v), x.shape[1] - n, 3)], 1)

        for patches, pred, target in blocks:
            n = int(nodes[patches[0]])
            x, y = x.index_add(0, patches, sums(pred, n)), y.index_add(0, patches, sums(target, n))
        return x, y

    def records(self):
        yield "layout", *self.layout_record()
        yield "layout with a boundary", *self.layout_record(border=True)
        yield "dense", *self.dense_record()

    def test_fluxes_are_the_node_sums_of_the_states(self):
        model = self.model()
        for name, record, ops in self.records():
            with torch.no_grad():
                x, y = self.node_sums(model, record, ops)
                got = list(self.GT.predict_bins(model, record, ops))
            self.assertTrue(torch.equal(torch.cat([p for p, _ in got]), torch.arange(record.geo.P)), name)
            torch.testing.assert_close(torch.cat([v for _, v in got]), x, rtol=1e-4, atol=1e-9, msg=name)
            target, den, base = record.bins()
            torch.testing.assert_close(target, y, rtol=1e-5, atol=1e-9, msg=name)
            # the normaliser is the patch's mean flux per bin and the floor
            torch.testing.assert_close(den - base, y.mean(1, keepdim=True), rtol=1e-2, atol=1e-4 * float(y.mean()), msg=name)
            with torch.no_grad():
                x, y = self.node_sums(model, record, ops, places=True)
                got = list(self.GT.predict_bins(model, record, ops, places=True))
            torch.testing.assert_close(torch.cat([v for _, (_, v) in got]), x, rtol=1e-4, atol=1e-9, msg=name)
            target, den, base = record.places()
            torch.testing.assert_close(target, y, rtol=1e-5, atol=1e-9, msg=name)
            nodes = self.GT.place_nodes(record)[:, None, None]
            torch.testing.assert_close(den - base, y.sum(1, keepdim=True) / nodes, rtol=1e-2, atol=1e-4 * float(y.mean()), msg=name)
            if name != "dense":
                self.assertGreater(len(torch.unique(nodes)), 1)             # patches of several lattices share one array
            # both are the same light
            torch.testing.assert_close(target.sum(1), record.bins()[0].sum(1), rtol=1e-5, atol=1e-9, msg=name)

    def test_loss_and_gradient(self):
        """Value and gradient equal those of the same loss on the node sums, in one part and in several."""
        GT = self.GT
        for name, record, ops in self.records():
            target, den, base = record.bins()
            for kind in GT.NORMALISERS:
                want = self.model()
                x, y = self.node_sums(want, record, ops)
                value = (((x - y) / GT.error_scale(kind, den, base, x.mean(1, keepdim=True))) ** 2).mean()
                value.backward()
                for part in (2048, 7):
                    model, light = self.model(), []
                    record.spatial.bin_response = GT.BinResponse(record, ops, part)
                    loss = GT.bin_loss(model, record, ops, kind, light)
                    loss.backward()
                    self.assertAlmostEqual(float(loss.detach()) / float(value.detach()), 1., places=4, msg=f"{name}, {kind}")
                    for (n, p), q in zip(model.named_parameters(), want.parameters()):
                        self.assertLess(float((p.grad - q.grad).norm() / q.grad.norm().clamp_min(1e-12)), 2e-3, f"{name}, {kind}, {n}")
                    predicted, traced = torch.stack(light).sum(0).tolist()
                    self.assertAlmostEqual(predicted / float(x.detach().sum()), 1., places=4)
                    self.assertAlmostEqual(traced / float(y.sum()), 1., places=4)

    def test_loss_and_gradient_with_the_places(self):
        """places adds the same loss of the fluxes per place node, a patch's mean taken over its own nodes."""
        GT = self.GT
        for name, record, ops in self.records():
            nodes = GT.place_nodes(record)[:, None, None]
            for kind in GT.NORMALISERS:
                want, value = self.model(), 0.
                for places, (target, den, base) in ((False, record.bins()), (True, record.places())):
                    x, y = self.node_sums(want, record, ops, places)
                    n = nodes if places else torch.full_like(nodes, record.geo.NB)
                    value = value + ((((x - y) / GT.error_scale(kind, den, base, x.sum(1, keepdim=True) / n)) ** 2).sum((1, 2)) / (3 * n[:, 0, 0])).mean()
                value.backward()
                for part in (2048, 7):
                    model = self.model()
                    record.spatial.bin_response = GT.BinResponse(record, ops, part)
                    loss = GT.bin_loss(model, record, ops, kind, places=True)
                    loss.backward()
                    self.assertAlmostEqual(float(loss.detach()) / float(value.detach()), 1., places=4, msg=f"{name}, {kind}")
                    for (n, p), q in zip(model.named_parameters(), want.parameters()):
                        self.assertLess(float((p.grad - q.grad).norm() / q.grad.norm().clamp_min(1e-12)), 2e-3, f"{name}, {kind}, {n}")
                self.assertGreater(float(loss.detach()), float(GT.bin_loss(model, record, ops, kind).detach()))

    def test_operators_elsewhere_or_of_another_form(self):
        """Operators in a store stay where they are; operators stored by azimuth offset give what they are applied as."""
        GT, model = self.GT, self.model()
        record, ops = self.layout_record()
        with torch.no_grad():
            want = torch.cat([v for _, v in GT.predict_bins(model, record, ops)])
            store = OperatorStore(ops)
            self.assertTrue(torch.equal(torch.cat([v for _, v in GT.predict_bins(model, record, store)]), want))
            self.assertEqual(len(store._staged), 0)
            nz = 4
            turned = {k: RotationOperator(K, nz, record.geo.NB // nz) for k, K in ops.items()}
            got = torch.cat([v for _, v in GT.predict_bins(model, record, turned)])
            x, _ = self.node_sums(model, record, turned)
            torch.testing.assert_close(got, x, rtol=1e-3, atol=1e-8)

    def test_evaluation_per_bin(self):
        GT, model = self.GT, self.model()
        for name, record, ops in self.records():
            with torch.no_grad():
                x, y = self.node_sums(model, record, ops)
                xs, ys = self.node_sums(model, record, ops, places=True)
            whole, fast = GT.evaluate(model, record, ops, normaliser="prediction"), GT.evaluate_bins(model, record, ops, "prediction")
            border = torch.zeros(record.geo.P, dtype=torch.bool)
            if record.boundary is not None:
                border[record.boundary["patches"]] = True
                self.assertAlmostEqual(fast["boundary"]["bin_l2"] / whole["boundary"]["bin_l2"], 1., places=3)
            for at, got, slow in ((~border, fast, whole),) + (((border, fast["boundary"], whole["boundary"]),) if border.any() else ()):
                self.assertAlmostEqual(got["bin_l2"] / float((x[at] - y[at]).norm() / y[at].norm()), 1., places=3, msg=name)
                self.assertAlmostEqual(got["patch_l2"] / float((x[at] - y[at]).sum(1).norm() / y[at].sum(1).norm()), 1., places=3, msg=name)
                self.assertAlmostEqual(got["place_l2"] / float((xs[at] - ys[at]).norm() / ys[at].norm()), 1., places=3, msg=name)
                for a, b in zip(got["flux_ratio"], slow["flux_ratio"]):
                    self.assertAlmostEqual(a / b, 1., places=3, msg=name)
            if name == "layout":
                self.assertAlmostEqual(fast["patch_l2"] / whole["patch_l2"], 1., places=3)
            self.assertTrue(model.training)
            self.assertAlmostEqual(fast["loss"] / float(GT.bin_loss(model, record, ops, "prediction").detach()), 1., places=4, msg=name)
            both = GT.evaluate_bins(model, record, ops, "prediction", places=True)
            self.assertAlmostEqual(both["loss"] / float(GT.bin_loss(model, record, ops, "prediction", places=True).detach()), 1., places=4, msg=name)

    def test_errors_of_the_nodes(self):
        """evaluate_nodes gives the errors of the states node by node, free of the noise of its two records."""
        GT, model = self.GT, self.model()
        record, ops = self.layout_record(border=True)
        at, rel = torch.arange(record.geo.P), lambda u, v: float((u - v).double().norm() / v.double().norm())
        with torch.no_grad():
            blocks = GT.boundary_blocks(model, record, ops, at)
        for got, edge in ((lambda r: (r, False))(GT.evaluate_nodes(model, record, record, ops)), (GT.evaluate_nodes(model, record, record, ops)["boundary"], True)):
            sets = [(x, y, x * y.sum(2, keepdim=True) / x.sum(2, keepdim=True)) for _, x, y, _, _, on in blocks if on == edge]
            flat = lambda k: torch.cat([b[k].flatten() for b in sets])
            bins = lambda k: torch.cat([b[k].sum(2).flatten() for b in sets])
            places = [v[(record.boundary["row"] >= 0) == edge] for v in GT.place_fluxes(model, record, ops)]
            whole, even = [v.sum(1, keepdim=True) for v in places], torch.zeros(*places[1].shape[:2], 1)
            for row, n in zip(even, GT.place_nodes(record)[(record.boundary["row"] >= 0) == edge].tolist()):
                hat = torch.tensor([.5] + [1.] * (round(n ** .5) - 2) + [.5])
                row[:int(n), 0] = torch.outer(hat, hat).flatten() / hat.sum() ** 2
            profile, level = rel(places[0] * whole[1] / whole[0], places[1]), rel(even * whole[1], places[1])
            for name, want in dict(nodes=rel(flat(0), flat(1)), bin=rel(bins(0), bins(1)), inside=rel(flat(2), flat(1)), place=rel(*places),
                                   patch=rel(*(v.sum(1) for v in places)), profile=profile, flat=level, profile_share=profile / level,
                                   inside_share=got["inside"] / got["even"]).items():
                self.assertAlmostEqual(got[name] / want, 1., places=3, msg=name)
                self.assertGreater(got[f"{name}_se"], 0.)
        # the validation of a training with single nodes names the same errors per patch and per direction bin
        single, by_node = GT.evaluate(model, record, ops), GT.evaluate_nodes(model, record, record, ops)
        for a, b in ((single, by_node), (single["boundary"], by_node["boundary"])):
            self.assertAlmostEqual(a["patch_l2"] / b["patch"], 1., places=3)
            self.assertAlmostEqual(a["bin_l2"] / b["bin"], 1., places=3)
        # noise of the packets, independent between the two records, drops out
        same, gen = GT.evaluate_nodes(model, record, record, ops), torch.Generator().manual_seed(11)
        noisy = []
        for _ in range(2):
            r = copy.copy(record)
            r.target = [(b * 2 * torch.rand(b.shape, generator=gen)).to(torch.float16) for b in record.target]
            r.boundary = dict(record.boundary, target=(record.boundary["target"] * 2 * torch.rand(record.boundary["target"].shape, generator=gen)).to(torch.float16))
            noisy.append(r)
        with_noise = GT.evaluate_nodes(model, *noisy, ops)
        for a, b in ((same, with_noise), (same["boundary"], with_noise["boundary"])):
            for name in ("patch", "place", "bin", "nodes", "inside", "even", "profile", "flat"):
                self.assertLess(abs(a[name] - b[name]), .03, name)
        self.assertGreater(GT.evaluate_nodes(model, noisy[0], noisy[0], ops)["inside"], same["inside"] + .05)       # of one record it does not
        self.assertTrue(model.training)
        # the same errors without some of the patches
        apart = torch.arange(record.geo.P) % 3 == 1
        both = GT.evaluate_nodes(model, record, record, ops, apart=apart)
        for a, b, edge in ((same, both, False), (same["boundary"], both["boundary"], True)):
            on = ((record.boundary["row"] >= 0) == edge) & ~apart
            places = [v[on] for v in GT.place_fluxes(model, record, ops)]
            self.assertAlmostEqual(b["rest"]["place"] / rel(*places), 1., places=3)
            self.assertAlmostEqual(b["rest"]["patch"] / rel(*(v.sum(1) for v in places)), 1., places=3)
            self.assertNotAlmostEqual(b["rest"]["patch"], b["patch"], places=5)
            self.assertEqual({k: v for k, v in b.items() if k not in ("rest", "boundary")}, {k: v for k, v in a.items() if k != "boundary"})

    def test_a_patch_that_holds_most_of_the_light(self):
        """training_eval.py: a second set of errors without the patches that hold 5 % or more of the squared flux of their part."""
        import numpy as np
        sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "coflo140"))
        import training_eval as TE
        gen = np.random.default_rng(3)
        P, glass = 400, np.arange(400) >= 360
        light = gen.uniform(.5, 1.5, (P, 64, 3))
        light[7] *= 200                                                     # one patch under a lamp, which the generator meets
        y = np.stack([light * gen.uniform(.99, 1.01, light.shape) for _ in range(2)])
        x = np.stack([light * np.where(np.arange(P) == 7, 1., 1.3)[:, None, None]] * 2)
        bright = TE.bright_patches(y, (~glass, glass))
        self.assertEqual(np.nonzero(bright)[0].tolist(), [7])
        groups = gen.integers(0, TE.GROUPS, P)
        row, edge = (TE.error_row(x, y, on, groups, bright) for on in (~glass, glass))
        self.assertLess(row["patch"], .05)
        self.assertAlmostEqual(row["rest"]["patch"], .3, delta=.01)
        self.assertAlmostEqual(row["rest"]["flux_ratio"][0], 1.3, delta=.01)
        self.assertEqual([b["patch"] for b in row["bright"]], [7])
        self.assertGreater(row["bright"][0]["share"], .95)
        self.assertEqual((edge["bright"], edge["rest"]["patch"]), ([], edge["patch"]))
        self.assertNotIn("rest", TE.error_row(x, y, glass, groups))

    def test_octaves_of_the_position(self):
        """Without octaves the generator is the one it was. With them patches a thousandth of the scene apart get tokens of their own."""
        GT, record = self.GT, self.layout_record()[0]
        plain, fine = self.model(), self.Generator(token=32, K=4, RHO=6, R_out=4, bin_embed=5, octaves=10)
        self.assertTrue(torch.equal(plain.features(record.geo), record.geo.x))
        self.assertEqual(self.Generator(**{k: v for k, v in plain.config.items() if k != "octaves"}).config, plain.config)
        geo = self.Geometry.from_dict(record.geo.to_dict(), "cpu")
        geo.x[1:] = geo.x[:1]
        geo.x[1, 0] += 1e-3
        geo.F.fill_(1. / geo.P)
        near = lambda m: float((lambda t: (t[1] - t[0]).norm() / t[0].norm())(m.tokens(geo).detach()))
        self.assertLess(near(plain), 2e-3)
        self.assertGreater(near(fine), 30 * near(plain))
        with tempfile.TemporaryDirectory() as tmp:
            GT.save(fine, Path(tmp) / "g.pt", {})
            again, _ = GT.load(Path(tmp) / "g.pt", "cpu")
            self.assertTrue(torch.equal(again.tokens(record.geo), fine.tokens(record.geo)))

    def test_patches_that_count_by_their_light(self):
        """by_light: the squared error of a flux over the patch's own mean flux and once more over the mean patch's light; value and gradient as from
        the states' node sums. A common factor on all patches has its minimum where the total light is right, and a patch at the mean of its targets."""
        GT, model = self.GT, self.model()
        for name, record, ops in self.records():
            nodes = GT.place_nodes(record)
            mean = record.bins()[0].sum(1).mean(0)

            def by_hand():
                total = 0.
                for places in (False, True):
                    x, _ = self.node_sums(model, record, ops, places)
                    y, _, base = record.places() if places else record.bins()
                    n = nodes[:, None, None] if places else torch.full_like(nodes, record.geo.NB)[:, None, None]
                    own = x.detach().sum(1, keepdim=True) / n + base
                    total = total + ((x - y) ** 2 / (own * mean / n) / (3 * n)).sum() / record.geo.P
                return total

            grads = []
            for loss in (by_hand(), GT.bin_loss(model, record, ops, "prediction", places=True, by_light=True)):
                model.zero_grad(set_to_none=True)
                loss.backward()
                grads.append((loss.detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
            torch.testing.assert_close(grads[1][0], grads[0][0], rtol=1e-4, atol=0, msg=name)
            self.assertLess(float((grads[1][1] - grads[0][1]).norm() / grads[0][1].norm()), 1e-3, name)
            e = GT.evaluate_bins(model, record, ops, "prediction", True, True)
            self.assertAlmostEqual(e["loss"] / float(grads[0][0]), 1., places=4)
        gen = torch.Generator().manual_seed(2)
        y = torch.logspace(-2, 2, 300)[:, None, None] * torch.rand((1, 8, 3), generator=gen)      # one profile, 300 patches from dark to bright
        wrong = torch.exp(1.2 * torch.randn((300, 1, 1), generator=gen))            # predictions that are off by a factor of their own on every patch
        mean = y.sum(1).mean(0)
        sums = lambda target: (target, target.mean(1, keepdim=True), torch.full((300, 1, 3), 1e-9))
        # The factor that all patches have in common ends where the total light is right with the weight, and at the mean of 1 / wrong without it
        for mean_, right in ((mean, y.sum((0, 1)) / (wrong * y).sum((0, 1))), (None, (1 / wrong).mean().expand(3))):
            log = torch.zeros(3, requires_grad=True)
            opt = torch.optim.SGD([log], lr=.05 if mean_ is not None else .2)
            for _ in range(600):
                opt.zero_grad()
                GT._sum_errors(log.exp() * wrong * y, sums(y), slice(None), "prediction", None, mean_).mean().backward()
                opt.step()
            torch.testing.assert_close(log.detach().exp(), right, rtol=1e-3, atol=0, msg=str(mean_ is None))
        level = torch.zeros((300, 1, 1), requires_grad=True)
        opt = torch.optim.Adam([level], lr=.02)
        noisy = [y * (.2 + 1.6 * (k % 2)) for k in range(2)]                         # two targets with the mean y
        for k in range(4000):
            opt.zero_grad()
            GT._sum_errors(level.exp() * y, sums(noisy[k % 2]), slice(None), "prediction", None, mean).sum().backward()
            opt.step()
        self.assertLess(float((level.detach().exp() - 1).abs().max()), .1)
        record, ops = self.layout_record()
        source = type("S", (), dict(__len__=lambda s: 1, load=lambda s, i, v, device="cpu": record))()
        kw = dict(steps=40, seed=1, chunk=0, steps_per_record=40, lr=5e-3, warmup=5, normaliser="prediction", every_patch=True, places=True, device="cpu")
        GT.initialise_scale(model, record, ops)
        before = GT.evaluate_bins(model, record, ops, "prediction")["patch_l2"]
        history = GT.train(model, source, ops, by_light=True, **kw)
        self.assertLess(GT.evaluate_bins(model, record, ops, "prediction")["patch_l2"], .8 * before)
        self.assertLess(history[-1]["loss"], history[0]["loss"])
        for wrong in (dict(chunk=4), dict(every_patch=False, places=False)):
            with self.assertRaises(ValueError):
                GT.train(self.model(), source, ops, by_light=True, **dict(kw, **wrong))

    def test_dark_pairs_are_left_out_of_the_sender_summary(self):
        """The sender summary evaluates the (patch, bin) pairs that hold light only: value and gradient are those over all pairs, in one part and in
        several; moments that are to be differentiated are taken whole."""
        model = self.model()
        record, _ = self.layout_record()
        gen, t = torch.Generator().manual_seed(4), model.tokens(record.geo).detach().requires_grad_(True)

        def dense(moments):
            c = torch.nn.functional.softplus(model.head_c(model._tb(t, record.geo))).view(record.geo.P, record.geo.NB, 3, model.K, 5)
            return torch.einsum("pbckr,pbrc->pck", c, moments)

        dark = record.moments * (torch.rand((record.geo.P, record.geo.NB, 1, 1), generator=gen) < .1)
        weight, size = torch.randn((record.geo.P, 3, model.K), generator=gen), model.SENDER_PATCHES
        inputs = [t, model.bin_emb, *model.head_c.parameters()]
        for moments in (dark, record.moments, torch.zeros_like(dark)):
            right = dense(moments)
            grads = torch.autograd.grad((right * weight).sum(), inputs)
            for part in (size, 1):
                model.SENDER_PATCHES = part
                got = model.sender_latent(t, record.geo, moments)
                torch.testing.assert_close(got, right, rtol=1e-5, atol=1e-7)
                for g, r in zip(torch.autograd.grad((got * weight).sum(), inputs), grads):
                    torch.testing.assert_close(g, r, rtol=1e-4, atol=1e-5)
                with torch.no_grad():
                    torch.testing.assert_close(model.sender_latent(t, record.geo, moments), right.detach(), rtol=1e-5, atol=1e-7)
            model.SENDER_PATCHES = size
        moments = dark.clone().requires_grad_(True)
        got, = torch.autograd.grad((model.sender_latent(t, record.geo, moments) * weight).sum(), moments)
        right, = torch.autograd.grad((dense(moments) * weight).sum(), moments)
        torch.testing.assert_close(got, right, rtol=1e-4, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "it is a GPU that adds in no fixed order")
    def test_equal_calls_on_a_gpu_give_equal_numbers(self):
        """Sums over the lit pairs of a patch and over what its places see do not show the order in which a GPU adds: two equal calls and their gradients
        are equal bit by bit."""
        record, _ = self.layout_record()
        self.cover(record)
        model, geo, moments = self.sight_model().cuda(), self.Geometry.from_dict(record.geo.to_dict(), "cuda"), record.moments.cuda()
        weight = torch.randn((geo.P, geo.NB, 3, 16), generator=torch.Generator().manual_seed(1)).cuda()
        weights = [p for n, p in model.named_parameters() if n != "node_modes"]                 # the modes are not part of the coefficients

        def call():
            t = model.tokens(geo)
            x = model.coefficients(t, geo, model.receiver_latent(t, model.sender_latent(t, geo, moments)), torch.arange(geo.P, device="cuda"))
            return [x.detach(), *torch.autograd.grad((x * weight).sum(), weights)]

        first = call()
        for _ in range(8):
            for k, (a, b) in enumerate(zip(first, call())):
                self.assertTrue(torch.equal(a, b), (k, float((a - b).abs().max())))

    def test_steps_that_take_the_dim_patches_in_turn(self):
        """shares: every step has the patches with most of the light, every other patch comes once in `turns` steps and counts so often; the mean of
        loss, gradient and light over the turns is that of a step over all patches."""
        GT, model = self.GT, self.model()
        for name, record, ops in self.records():
            light = record.bins()[0].double().sum((1, 2))
            for part in (2, 2048):
                shares = GT.StepShares(record, ops, .6, 3, seed=5, part=part)
                met = [torch.cat([shares.response.parts[i] for i, _ in shares.step(k)]) for k in range(4)]
                counted = sum(torch.zeros(record.geo.P).index_add(0, shares.response.parts[i], torch.full((len(shares.response.parts[i]),), w)) for k in range(3) for i, w in shares.step(k))
                self.assertTrue(torch.equal(counted, torch.full_like(counted, 3.)), name)
                self.assertEqual(met[0].tolist(), met[3].tolist())
                every = [p for p in range(record.geo.P) if all(p in m for m in met)]
                self.assertGreaterEqual(float(light[every].sum() / light.sum()), .6)
                self.assertGreaterEqual(float(light[every].min()), float(light.sort(descending=True).values[shares.first - 1]))
                grads, sums, total = [], [], 0.
                for take in ((None,), range(3)):
                    model.zero_grad(set_to_none=True)
                    note, value = [], 0.
                    for k in take:
                        loss = GT.bin_loss(model, record, ops, "prediction", note, None, True, True, *(() if k is None else (shares, k))) / len(take)
                        loss.backward()
                        value += float(loss.detach())
                    grads.append((value, torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
                    sums.append(torch.stack(note).sum(0) / len(take))
                self.assertAlmostEqual(grads[1][0] / grads[0][0], 1., places=4, msg=name)
                self.assertLess(float((grads[1][1] - grads[0][1]).norm() / grads[0][1].norm()), 1e-4, name)
                torch.testing.assert_close(sums[1], sums[0], rtol=1e-5, atol=0)
        record, ops = self.layout_record()
        whole = GT.StepShares(record, ops, 1., 4, seed=0)
        self.assertEqual((whole.first, len(whole.step(2))), (record.geo.P, len(whole.response.parts)))
        source = type("S", (), dict(__len__=lambda s: 1, load=lambda s, i, v, device="cpu": record))()
        kw = dict(steps=40, seed=1, chunk=0, steps_per_record=15, lr=5e-3, warmup=5, normaliser="prediction", every_patch=True, places=True, by_light=True, shares=(.6, 3), device="cpu")
        GT.initialise_scale(model, record, ops)
        before = GT.evaluate_bins(model, record, ops, "prediction")["patch_l2"]
        history = GT.train(model, source, ops, **kw)
        self.assertLess(GT.evaluate_bins(model, record, ops, "prediction")["patch_l2"], .8 * before)
        with tempfile.TemporaryDirectory() as tmp:                                  # a stop inside a visit: the groups are those of the visit
            again, path = self.model(), Path(tmp) / "run.pt"
            GT.initialise_scale(again, record, ops)
            GT.train(again, source, ops, checkpoint=path, checkpoint_every=10, stop_after_checkpoint=lambda step: step == 20, **kw)
            rest = GT.train(self.model(), source, ops, checkpoint=path, checkpoint_every=10, resume=True, **kw)
            self.assertEqual(len(rest), 40)
            for a, b in zip(history, rest):                                         # equal up to the order of the sums of several threads
                self.assertLess(abs(a["loss"] / b["loss"] - 1), 1e-3)
            with self.assertRaises(ValueError):
                GT.train(self.model(), source, ops, checkpoint=path, checkpoint_every=10, resume=True, **dict(kw, shares=None))
        with self.assertRaises(ValueError):
            GT.train(self.model(), source, ops, **dict(kw, by_light=False))

    def sight_model(self, seed=3):
        torch.manual_seed(seed)
        m = self.Generator(token=32, K=4, RHO=6, R_out=16, bin_embed=5, by_place=True, sight=8)
        m.scale_ready.fill_(True)
        return m

    def cover(self, record, seed=6):
        """Gives the record's geometry what the 4 x 4 places of its patches see: patches and open space; two places in five are covered.
        Returns those [P, 16]."""
        P, gen = record.geo.P, torch.Generator().manual_seed(seed)
        reach = torch.randint(0, P + 1, (P, 16, record.geo.NB), generator=gen, dtype=torch.int32)
        covered = torch.rand((P, 16), generator=gen) < .4
        covered[covered.all(1), 0] = False
        reach[covered] = P + 1
        record.geo.reach, record.geo.bin_share = reach, torch.full((record.geo.NB,), 1. / record.geo.NB)
        return covered

    def test_generator_that_reads_what_the_places_see(self):
        """The fluxes of a generator with sight are the sums of its states, linear in the source and non-negative; at first all places of a patch take
        the same part; a generator without the choice does not read what is seen."""
        plain, model = self.model(by_place=True), self.sight_model()
        for name, record, ops in self.records():
            geo, everything = record.geo, torch.arange(record.geo.P)
            t = model.tokens(geo)
            with self.assertRaises(ValueError):
                model.seen(t, geo, everything)
            with torch.no_grad():
                before = plain(geo, record.moments, everything)
                self.cover(record)
                self.assertTrue(torch.equal(before, plain(geo, record.moments, everything)), name)
                self.assertTrue(torch.equal(model.seen(t, geo, everything)[1], torch.ones(geo.P, 16, 3, 4)), name)
                trained = self.sight_model()
                torch.nn.init.normal_(trained.head_w[-1].weight, 0., 3., generator=torch.Generator().manual_seed(1))
                by_bin, part = trained.seen(t, geo, everything)
                torch.testing.assert_close(part.mean(1), torch.ones(geo.P, 3, 4), rtol=1e-5, atol=0, msg=name)
                self.assertGreater(float(part.std(1).mean()), .1, name)
                some = torch.tensor([3, 2])
                for x, y in zip(trained.seen(t, geo, some), (by_bin[some], part[some])):
                    torch.testing.assert_close(x, y, msg=name)
                for places in (False, True):
                    x, _ = self.node_sums(trained, record, ops, places=places)
                    got = torch.cat([v[places] if places else v for _, v in self.GT.predict_bins(trained, record, ops, places=places)])
                    torch.testing.assert_close(got, x, rtol=1e-4, atol=1e-9, msg=name)
                one = trained(geo, record.moments, some)
                self.assertGreaterEqual(float(one.min()), 0., name)
                torch.testing.assert_close(trained(geo, 3 * record.moments, some), 3 * one, rtol=1e-5, atol=0, msg=name)
                self.assertEqual(float(trained(geo, 0 * record.moments, some).abs().max()), 0., name)
            again = self.Geometry.from_dict(geo.to_dict(), "cpu")
            self.assertTrue(torch.equal(again.reach, geo.reach) and torch.equal(again.bin_share, geo.bin_share), name)
        with tempfile.TemporaryDirectory() as tmp:
            self.GT.save(trained, Path(tmp) / "g.pt", {})
            again, _ = self.GT.load(Path(tmp) / "g.pt", "cpu")
            self.assertTrue(torch.equal(again(geo, record.moments, some), one))
        for wrong in (dict(by_place=False), dict(R_out=9)):
            with self.assertRaises(ValueError):
                self.Generator(**dict(dict(by_place=True, sight=8), **wrong))

    def test_shares_of_the_places_at_any_level(self):
        """The share of a place is softplus(raw) over its mean over the places. A common level of raw is held by no gradient; at one where softplus is 0
        in float32 for all places the shares are what they are at any low level, and their gradient is finite (the training of BMW27 ended in NaN there)."""
        record, _ = self.layout_record()
        self.cover(record)
        geo, everything, model = record.geo, torch.arange(record.geo.P), self.sight_model()
        torch.nn.init.normal_(model.head_w[-1].weight, 0., 3., generator=torch.Generator().manual_seed(1))
        t, held, found = model.tokens(geo).detach(), {}, {}
        hook = model.head_w.register_forward_hook(lambda m, i, o: held.update(raw=o.detach()))
        for level in (0., -40., -400.):
            with torch.no_grad():
                model.head_w[-1].bias.fill_(level)
            model.zero_grad(set_to_none=True)
            part = found[level] = model.seen(t, geo, everything)[1]
            (part ** 2).sum().backward()
            grad = model.head_w[-1].weight.grad
            self.assertTrue(bool(part.isfinite().all()) and bool(grad.isfinite().all()), level)
            self.assertGreater(float(grad.abs().max()), 0., level)
            if level > -400.:                                   # the plain formula, in numbers that still hold it
                y = torch.nn.functional.softplus(held["raw"].double(), threshold=1000).view(geo.P, 16, 3, 4)
                torch.testing.assert_close(part.double(), y / y.mean(1, keepdim=True), rtol=1e-4, atol=1e-6, msg=str(level))
        hook.remove()
        self.assertEqual(float(torch.nn.functional.softplus(held["raw"]).max()), 0.)
        torch.testing.assert_close(found[-400.], found[-40.], rtol=1e-3, atol=1e-6)

    def test_training_stops_when_a_gradient_is_not_finite(self):
        """The step that would turn the weights into NaN is not taken, and the training does not go on."""
        GT = self.GT
        record, ops = self.layout_record()
        source = type("S", (), dict(__len__=lambda s: 1, load=lambda s, i, v, device="cpu": record))()
        model = self.model()
        GT.initialise_scale(model, record, ops)
        held, calls = model.coefficients, []

        def broken(*args):
            calls.append(1)
            return held(*args) * (float("nan") if len(calls) > 3 else 1.)

        model.coefficients = broken
        with self.assertRaises(FloatingPointError):
            GT.train(model, source, ops, steps=10, seed=1, chunk=0, steps_per_record=10, lr=5e-3, normaliser="prediction", every_patch=True, device="cpu")
        self.assertTrue(all(bool(p.isfinite().all()) for p in model.parameters()))
        self.assertEqual(len(calls), 4)

    def test_sight_finds_the_covered_places(self):
        """Light that is missing on the covered places of every patch: a generator that reads what the places see learns it."""
        GT = self.GT
        record, ops = self.layout_record()
        covered, everything = self.cover(record), torch.arange(record.geo.P)
        teacher = self.sight_model(seed=8)
        held = teacher.coefficients
        teacher.coefficients = lambda t, geo, z, patches: held(t, geo, z, patches) * (~covered[patches])[:, None, None, :]
        with torch.no_grad():
            for rows, pred, k, local in GT.predict_blocks(teacher, record, ops, everything):
                record.target[k][local] = (pred / record.unit).to(record.target[k].dtype)
        record._sums = None
        source = type("S", (), dict(__len__=lambda s: 1, load=lambda s, i, v, device="cpu": record))()
        error = {}
        for name, model in (("plain", self.Generator(token=32, K=4, RHO=6, R_out=16, bin_embed=5, by_place=True)), ("sight", self.sight_model())):
            GT.initialise_scale(model, record, ops)
            GT.train(model, source, ops, steps=200, seed=1, chunk=0, steps_per_record=200, lr=1e-2, lr_final=1e-3, warmup=5, normaliser="prediction",
                     every_patch=True, places=True, device="cpu")
            error[name] = GT.evaluate_bins(model, record, ops, "prediction")["place_l2"]
        self.assertLess(error["sight"], .5 * error["plain"], error)

    def test_target_in_host_memory(self):
        record, _ = self.layout_record(border=True)
        want = record.sums()
        held, _ = self.layout_record(border=True, host=True)
        for a, b in zip(want, held.sums()):
            self.assertTrue(torch.equal(a, b))

    def test_training(self):
        """A training with every patch in each step lowers the error of every direction bin, resumes on its path, and is told apart from one
        without."""
        GT = self.GT
        record, ops = self.layout_record(border=True)
        source = type("S", (), dict(__len__=lambda s: 1, load=lambda s, i, v, device="cpu": record))()
        kw = dict(steps=40, seed=1, chunk=4, steps_per_record=20, lr=5e-3, lr_final=1e-3, warmup=5, normaliser="prediction", every_patch=True, device="cpu")
        model = self.model()
        GT.initialise_scale(model, record, ops)
        before = GT.evaluate_bins(model, record, ops, "prediction")
        history = GT.train(model, source, ops, **kw)
        after = GT.evaluate_bins(model, record, ops, "prediction")
        self.assertLess(after["bin_l2"], before["bin_l2"])
        self.assertLess(after["boundary"]["bin_l2"], before["boundary"]["bin_l2"])
        self.assertTrue(all(0 < h["bin_loss"] < h["loss"] for h in history))
        # the light is that of all patches
        self.assertAlmostEqual(history[0]["traced"] / float(record.bins()[0].double().sum()), 1., places=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.pt"
            again = self.model()
            GT.initialise_scale(again, record, ops)
            GT.train(again, source, ops, checkpoint=path, checkpoint_every=10, stop_after_checkpoint=lambda step: step == 20, **kw)
            with self.assertRaises(ValueError):
                GT.train(self.model(), source, ops, checkpoint=path, checkpoint_every=10, resume=True, **dict(kw, every_patch=False))
            rest = GT.train(self.model(), source, ops, checkpoint=path, checkpoint_every=10, resume=True, **kw)
            self.assertEqual(len(rest), 40)
            for a, b in zip(history, rest):
                self.assertEqual(a["loss"], b["loss"])
            # a checkpoint from before the choice has no such loss
            GT.train(self.model(), source, ops, checkpoint=path, checkpoint_every=10, stop_after_checkpoint=lambda step: step == 10, **dict(kw, every_patch=False))
            held = torch.load(path, weights_only=False)
            del held["meta"]["every_patch"]
            torch.save(held, path)
            with self.assertRaises(ValueError):
                GT.train(self.model(), source, ops, checkpoint=path, checkpoint_every=10, resume=True, **kw)

    def test_modes_by_place(self):
        """The node modes start as places of the patch: equal parts of all are even light on every lattice, one alone is not; the other weights
        are those of a generator without the choice."""
        from coflo.transport.generator import place_modes
        plain, model = self.model(), self.model(by_place=True)
        for (n, p), q in zip(model.named_parameters(), plain.parameters()):
            self.assertEqual(torch.equal(p, q), n != "node_modes", n)
        for s, a in ((7, 7), (5, 11), (4, 2), (2, 2)):
            B = model.modes((s, a)).detach().double()
            hat = lambda n: torch.tensor([.5] + [1.] * (n - 2) + [.5], dtype=torch.float64) / (n - 1)
            even = torch.einsum("u,v,z,p->uvzp", hat(s), hat(s), hat(a), hat(a)).reshape(-1)
            torch.testing.assert_close(B.sum(1), torch.ones(4, dtype=torch.float64), rtol=1e-5, atol=0)
            torch.testing.assert_close(B.mean(0), even, rtol=2e-2, atol=1e-6)
            place = B.view(4, s, s, -1).sum(3)
            corner = place[:, [0, 0, -1, -1], [0, -1, 0, -1]] / (hat(s)[0] ** 2)                 # radiance at the corners over even light
            self.assertGreater(float(corner.diagonal().min()), 1.5)
            self.assertLess(float((corner - torch.diag(corner.diagonal())).max()), 1.3 if s == 2 else .7)
        with self.assertRaises(ValueError):
            place_modes(6, 7, 7)
        with tempfile.TemporaryDirectory() as tmp:
            self.GT.save(model, Path(tmp) / "g.pt", {})
            again, _ = self.GT.load(Path(tmp) / "g.pt", "cpu")
            self.assertTrue(torch.equal(again.node_modes, model.node_modes))

    def test_training_with_the_places(self):
        """The comparison per place node teaches how the light lies over the patches, once there are modes that differ by place; the choice belongs
        to the settings of a training."""
        GT = self.GT
        record, ops = self.layout_record()
        tilt = torch.rand((record.geo.P, 1, 1, 1, 1), generator=torch.Generator().manual_seed(5)) * 2 - 1       # light that grows or falls over a patch
        for k, ((s, a), members) in enumerate(zip(record.layout.outgoing.sizes, record.layout.outgoing.members)):
            hat = torch.tensor([.5] + [1.] * (s - 2) + [.5])                    # a node of the rim holds half the light of an inner one
            along = (1 + tilt[members] * torch.linspace(-1., 1., s).view(1, 1, s, 1, 1)) * hat.view(1, 1, s, 1, 1)
            record.target[k] = (record.target[k].unflatten(2, (s, s, -1)).flatten(3, 4) * along).unflatten(3, (s, -1)).mul(hat.view(1, 1, 1, s, 1, 1)).flatten(2, 4)
        record._sums = None
        source = type("S", (), dict(__len__=lambda s: 1, load=lambda s, i, v, device="cpu": record))()
        kw = dict(steps=200, seed=1, chunk=1, steps_per_record=200, lr=1e-2, lr_final=1e-3, warmup=5, normaliser="prediction", every_patch=True, device="cpu")
        error = {}
        for places in (False, True):
            model = self.model(by_place=True)
            GT.initialise_scale(model, record, ops)
            GT.train(model, source, ops, places=places, **kw)
            error[places] = GT.evaluate_bins(model, record, ops, "prediction")
        self.assertLess(error[True]["place_l2"], .6 * error[False]["place_l2"], error)
        self.assertLess(error[True]["patch_l2"], 1.5 * error[False]["patch_l2"], error)
        for wrong in (dict(places=True, every_patch=False), dict(chunk=0, every_patch=False)):
            with self.assertRaises(ValueError):
                GT.train(self.model(), source, ops, **dict(kw, **wrong))
        model = self.model(by_place=True)                               # the fluxes of all patches alone, no single nodes
        GT.initialise_scale(model, record, ops)
        history = GT.train(model, source, ops, places=True, **dict(kw, chunk=0))
        self.assertEqual(history[-1]["loss"], history[-1]["bin_loss"])
        self.assertLess(GT.evaluate_bins(model, record, ops, "prediction")["place_l2"], .6 * error[False]["place_l2"])
        with tempfile.TemporaryDirectory() as tmp:
            kw = dict(kw, steps=4, steps_per_record=4, checkpoint=Path(tmp) / "run.pt", checkpoint_every=2)
            GT.train(self.model(), source, ops, stop_after_checkpoint=lambda step: step == 2, **kw)
            with self.assertRaises(ValueError):
                GT.train(self.model(), source, ops, places=True, resume=True, **kw)

    def test_targets_of_a_configuration_are_pooled(self):
        """The comparison per bin uses the mean over the records of the configuration so far, every sample of packets once; a training that was
        interrupted within a visit goes on with the same means."""
        GT = self.GT
        base, ops = self.layout_record(border=True)
        gen = torch.Generator().manual_seed(4)
        target, den, floor, *places = base.sums()
        own = [tuple(x if k in (1, 2, 4, 5) else 2 * x * f for k, x in enumerate((target, den, floor, *places))) for f in torch.rand((3, base.geo.P, 1, 3), generator=gen)]
        mean = lambda n, k=0: sum(t[k] for t in own[:n]) / n

        class Source:
            def __init__(self):
                self.seen = []

            def __len__(self):
                return 1

            def load(self, index, visit, device="cpu"):
                record = copy.copy(base)
                record._sums = own[visit]
                self.seen.append((visit, record))
                return record

        kw = dict(steps=30, seed=1, chunk=4, steps_per_record=10, lr=5e-3, warmup=5, normaliser="prediction", every_patch=True, device="cpu", checkpoint_every=5)
        whole, first, rest = Source(), Source(), Source()
        history = GT.train(self.model(), whole, ops, **kw)
        with tempfile.TemporaryDirectory() as tmp:
            GT.train(self.model(), first, ops, checkpoint=Path(tmp) / "run.pt", stop_after_checkpoint=lambda step: step == 15, **kw)
            again = GT.train(self.model(), rest, ops, checkpoint=Path(tmp) / "run.pt", resume=True, **kw)
        self.assertEqual([[v for v, _ in q.seen] for q in (whole, first, rest)], [[0, 1, 2], [0, 1], [1, 2]])
        for source in (whole, first, rest):
            for visit, record in source.seen:
                torch.testing.assert_close(record.bins()[0], mean(visit + 1), rtol=1e-6, atol=0)
                torch.testing.assert_close(record.bins()[1], den, rtol=1e-6, atol=0)
                torch.testing.assert_close(record.places()[0], mean(visit + 1, 3), rtol=1e-6, atol=0)
        for a, b in zip(history, again):
            self.assertLess(abs(a["loss"] / b["loss"] - 1), 1e-3)
        # files hold the same packets at every visit; they are samples of one configuration only when the source says so
        self.assertEqual(GT.FileRecords(["a", "b"]).sample(1, 7), (1, 1))
        self.assertEqual(GT.FileRecords(["a", "b"], same=True).sample(1, 7), (0, 1))


if __name__ == "__main__":
    unittest.main()
