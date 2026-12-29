"""What the training loss divides the squared error by (global_training.NORMALISERS)."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mitsuba as mi
import torch

if mi.variant() is None:
    mi.set_variant("cuda_ad_rgb" if torch.cuda.is_available() else "llvm_ad_rgb")

from coflo.training import global_training as GT


def scale_gradient(kind, factor, floor=0.):
    """d loss / d log(factor) of one patch whose prediction is factor x its target (target 1)."""
    log = torch.tensor(math.log(factor), dtype=torch.float64, requires_grad=True)
    pred, base = log.exp().view(1, 1), torch.full((1, 1), floor, dtype=torch.float64)
    (((pred - 1.) / GT.error_scale(kind, 1. + base, base, pred)) ** 2).sum().backward()
    return float(log.grad)


def best_scale(kind, spread, count=4801):
    """The common factor at which the gradient of the loss vanishes when the predictions are off by log-normal factors."""
    z = torch.linspace(-12., 12., count, dtype=torch.float64)
    share, z = torch.softmax(-z ** 2 / 2, 0), z * spread
    base = torch.zeros((), dtype=torch.float64)

    def slope(log):
        log = torch.tensor(log, dtype=torch.float64, requires_grad=True)
        pred = (z + log).exp()
        (share * ((pred - 1.) / GT.error_scale(kind, base + 1., base, pred)) ** 2).sum().backward()
        return float(log.grad)

    lo, hi = -20., 20.
    for _ in range(80):
        mid = .5 * (lo + hi)
        lo, hi = (lo, mid) if slope(mid) > 0 else (mid, hi)
    return math.exp(.5 * (lo + hi))


class TestNormaliser(unittest.TestCase):
    def test_all_forms_agree_where_the_prediction_is_the_target(self):
        gen = torch.Generator().manual_seed(0)
        y, base = torch.rand((50, 3), generator=gen, dtype=torch.float64), torch.full((1, 3), .05, dtype=torch.float64)
        for kind in GT.NORMALISERS:
            torch.testing.assert_close(GT.error_scale(kind, y + base, base, y), y + base)

    def test_no_gradient_runs_through_the_normaliser(self):
        x = torch.rand(5, 3, requires_grad=True)
        for kind in GT.NORMALISERS:
            self.assertFalse(GT.error_scale(kind, torch.ones(5, 3), torch.full((1, 3), .05), x).requires_grad)

    def test_pull_of_a_patch_that_is_too_bright_or_too_dark(self):
        """Eq. 20 pulls a patch that is 100 x too bright a million times harder than one that is 100 x too dark; the symmetric form
        pulls both alike, and the prediction's own mean turns the ratio round."""
        for factor in (2., 10., 100.):
            up, down = (scale_gradient("symmetric", f) for f in (factor, 1 / factor))
            self.assertAlmostEqual(up, 4 * (factor - 1) / (factor + 1), places=9)
            self.assertAlmostEqual(up, -down, places=9)
            self.assertAlmostEqual(scale_gradient("target", factor), 2 * factor * (factor - 1), places=6)
            self.assertAlmostEqual(scale_gradient("prediction", factor), 2 * (factor - 1) / factor, places=9)
            self.assertAlmostEqual(scale_gradient("prediction", 1 / factor), 2 * (1 - factor), places=6)
        self.assertLess(abs(scale_gradient("target", .01)), .02)

    def test_common_scale_of_predictions_that_are_off_by_random_factors(self):
        """Log-normal errors with median 1 and variance v: the loss is stationary at the common scale exp(-3 v / 2) for Eq. 20, exp(v / 2)
        with the prediction's own mean, 1 for the symmetric form."""
        for spread in (.5, 1., 2.):
            self.assertAlmostEqual(math.log(best_scale("target", spread)), -1.5 * spread ** 2, delta=1e-6)
            self.assertAlmostEqual(math.log(best_scale("symmetric", spread)), 0., delta=1e-6)
            self.assertAlmostEqual(math.log(best_scale("prediction", spread)), .5 * spread ** 2, delta=1e-6)

    def test_where_a_patch_settles_when_its_targets_are_noisy(self):
        """Targets with log-normal noise of variance w around the light 1 (mean): the brightness at which the gradient vanishes is
        exp(-2 w) for Eq. 20, exp(-w / 2) for the symmetric form and 1 for the prediction's own mean, whose gradient is linear in the target."""
        z = torch.linspace(-12., 12., 4801, dtype=torch.float64)
        share, base = torch.softmax(-z ** 2 / 2, 0), torch.zeros((), dtype=torch.float64)
        for spread in (.5, 1.):
            w = spread ** 2
            y = (z * spread - w / 2).exp()

            def slope(kind, log):
                log = torch.tensor(log, dtype=torch.float64, requires_grad=True)
                pred = log.exp().expand(len(y))
                (share * ((pred - y) / GT.error_scale(kind, y, base, pred)) ** 2).sum().backward()
                return float(log.grad)

            for kind, settled in dict(target=-2 * w, symmetric=-w / 2, prediction=0.).items():
                self.assertLess(slope(kind, settled - 1e-4), 0., kind)
                self.assertGreater(slope(kind, settled + 1e-4), 0., kind)

    def test_records_without_a_floor_of_their_own(self):
        x = torch.rand(5, 3)
        torch.testing.assert_close(GT.error_scale("target", x, None, x), x)
        for kind in ("prediction", "symmetric"):
            with self.assertRaises(ValueError):
                GT.error_scale(kind, x, None, x)
        with self.assertRaises(ValueError):
            GT.error_scale("other", x, x, x)

    def test_totals_of_a_layout_split_into_target_and_floor(self):
        class Part:
            def __init__(self, patches, per):
                self.patches, self.count, self.lattice = patches, len(patches), type("L", (), dict(per=per))
                self.values = torch.rand(self.count * 4 * per, 3, generator=torch.Generator().manual_seed(per))

        car = type("C", (), dict(NP=7, NB=4, device="cpu"))
        field = type("F", (), dict(carrier=car, parts=[Part(torch.tensor([0, 2, 5]), 6), Part(torch.tensor([1, 3, 4, 6]), 10)]))
        per = torch.tensor([6, 10, 6, 10, 10, 6, 10])
        total, den, base, mean = GT._layout_totals(field, type("P", (), dict(per=staticmethod(lambda: per))), .25)
        nodes = (per * 4).double()[:, None]
        torch.testing.assert_close(den, ((total + .25 * total.mean(0, keepdim=True)) / nodes).float(), rtol=0, atol=0)
        torch.testing.assert_close((den - base).double(), total / nodes, rtol=1e-6, atol=0)
        self.assertAlmostEqual(mean, float(total.sum() / (3 * nodes.sum())), places=12)

    def test_a_record_read_with_another_floor(self):
        """The same normaliser as if the record had been built with that floor, on surface and boundary patches."""
        gen = torch.Generator().manual_seed(1)
        light = torch.logspace(-6, 1, 40)[:, None] * torch.rand(40, 3, generator=gen)
        build = lambda floor, shape: ((light + floor * light.mean(0)).view(shape), (floor * light.mean(0)).expand(40, 3).reshape(shape))
        def record(floor):
            (den, base), (d, b) = build(floor, (40, 3)), build(floor, (40, 1, 1, 3))
            return SimpleNamespace(den=den, base=base, boundary=dict(den=d, base=b[:1]), info=dict(floor=floor), _sums=1)
        a, b = record(.5), record(.05)
        GT.Record.set_floor(a, .05)
        for x, y in ((a.den, b.den), (a.base, b.base), (a.boundary["den"], b.boundary["den"]), (a.boundary["base"], b.boundary["base"])):
            torch.testing.assert_close(x, y, rtol=1e-5, atol=0)
        self.assertEqual((a.info["floor"], a._sums), (.05, None))


class Line(torch.nn.Module):
    """A stand-in for a generator on a CellRecord: one factor per patch and channel times the source."""

    def __init__(self, patches):
        super().__init__()
        self.log = torch.nn.Parameter(torch.zeros(patches, 3))
        self.register_buffer("scale_ready", torch.tensor(True))
        self.config = {}

    def outgoing(self, geo, source):
        return None, self.log.exp()[:, None] * source


class Lines:
    """Records of one configuration: targets of patches whose light spans four orders of magnitude, with noise."""

    def __init__(self, noise=.3):
        self.noise = noise

    def __len__(self):
        return 1

    def load(self, index, visit, device="cpu"):
        gen = torch.Generator().manual_seed(100 + visit)
        light = torch.logspace(-3, 1, 40)[:, None, None].expand(40, 8, 3)
        target = light * (1 + self.noise * torch.randn(light.shape, generator=gen)).clamp_min(0)
        return GT.CellRecord(type("G", (), dict(P=40)), torch.ones(40, 8, 3), target, .05)


class TestTraining(unittest.TestCase):
    def run_training(self, kind, **more):
        torch.manual_seed(0)
        model = Line(40)
        history = GT.train(model, Lines(), None, steps=300, seed=0, chunk=None, steps_per_record=50, lr=.1, lr_final=1e-3, warmup=5, clip=1.,
                           normaliser=kind, device="cpu", **more)
        return model, history

    def test_every_form_reaches_the_light_of_every_patch(self):
        light = torch.logspace(-3, 1, 40)
        for kind in GT.NORMALISERS:
            model, _ = self.run_training(kind)
            bright = light > .05 * light.mean()                    # patches above the floor
            self.assertLess(float((model.log.detach().exp().mean(1) / light - 1)[bright].abs().max()), .15, kind)

    def test_the_choice_belongs_to_the_run_that_a_checkpoint_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.pt"
            _, whole = self.run_training("symmetric", checkpoint=path, checkpoint_every=100)
            with self.assertRaises(ValueError):
                self.run_training("target", checkpoint=path, resume=True)
            path.unlink()
            _, first = self.run_training("symmetric", checkpoint=path, checkpoint_every=100, stop_after_checkpoint=lambda step: step == 200)
            self.assertEqual(len(first), 200)
            _, both = self.run_training("symmetric", checkpoint=path, checkpoint_every=100, resume=True)
            self.assertEqual([h["loss"] for h in both], [h["loss"] for h in whole])
            # a checkpoint from before the choice is one of Eq. 20
            path.unlink()
            self.run_training("target", checkpoint=path, checkpoint_every=100, stop_after_checkpoint=lambda step: step == 200)
            held = torch.load(path, weights_only=False)
            del held["meta"]["normaliser"]
            torch.save(held, path)
            self.assertEqual(len(self.run_training("target", checkpoint=path, checkpoint_every=100, resume=True)[1]), 300)
            torch.save(held, path)
            with self.assertRaises(ValueError):
                self.run_training("prediction", checkpoint=path, checkpoint_every=100, resume=True)


if __name__ == "__main__":
    unittest.main()
