"""The Reconstructor (coflo.rendering.reconstructor): its kernels against the same on tensors, its two networks, and its place behind the first-hit camera."""
import gc
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.rendering import reconstructor as rc                         # noqa: E402

H, W = 40, 56


def shots(spp, seed, shapes=4):
    """First hits of random blocks of shapes, some samples of nothing."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    key = torch.randint(0, shapes, (H // 8, W // 8), generator=gen, device="cuda").repeat_interleave(8, 0).repeat_interleave(8, 1)
    key = key[:, :, None].repeat(1, 1, spp)
    other = torch.rand((H, W, spp), generator=gen, device="cuda")
    key = torch.where(other < .1, -1, torch.where(other < .2, 0, key)).view(-1).to(torch.int32).contiguous()
    return dict(key=key, shade=torch.rand((H * W * spp, 8), generator=gen, device="cuda").half().contiguous())


def lights(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [4 * torch.rand((H * W, 3), generator=gen, dtype=torch.float64, device="cuda") ** 4 for _ in range(3)]


def same(key, dy, dx):
    """[H, W]: of the pairs of a sample of a pixel and one of the pixel (dy, dx) further the share on one shape; the borders mirrored."""
    at = lambda i, n: torch.where(i < 0, -i, torch.where(i >= n, 2 * n - 2 - i, i))
    y, x = at(torch.arange(H, device="cuda") + dy, H), at(torch.arange(W, device="cuda") + dx, W)
    return ((key[:, :, :, None] == key[y][:, x][:, :, None]) & (key[:, :, :, None] >= 0)).double().mean((2, 3))


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class ReconstructorTest(unittest.TestCase):
    def test_what_the_network_is_told(self):
        parts, r = lights(1), rc.Reconstructor(rc.Network("folded"))
        for spp in (1, 2, 3, 4):
            s = shots(spp, spp)
            told, light = r.tell(*parts, s, spp, (W, H), fold=1)
            told, key, shade = told.view(H, W, -1).double(), s["key"].view(H, W, spp), s["shade"].view(H, W, spp, 8).double()
            low, high = (x.view(H, W, 3) for x in (parts[0] + parts[1], parts[2]))
            torch.testing.assert_close(light.view(H, W, 8)[:, :, :6].double(), torch.cat((low, high), 2), rtol=1e-3, atol=1e-6)
            hit = (key >= 0)[..., None].double()
            mean = lambda x: (x * hit).sum(2) / hit.sum(2).clamp_min(1)
            bright = lambda x: (x * torch.tensor([.2126, .7152, .0722], dtype=torch.float64, device="cuda")).sum(-1, keepdim=True)
            albedo = mean(shade[..., 4:7])
            ring = lambda k: sum(same(key, k * dy, k * dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx) / 8
            want = torch.cat((torch.log1p(low), torch.log1p(high), hit.mean(2), *(same(key, *d)[..., None] for d in ((0, 0), (0, 1), (1, 0), (1, 1), (1, -1))), *(ring(k)[..., None] for k in (2, 4, 8)),
                              mean(shade[..., :3]), mean(shade[..., 3:4]) / 5, torch.full_like(low[..., :1], np.log2(spp) / 11), albedo, (mean(bright(shade[..., 4:7]) ** 2) - bright(albedo) ** 2).clamp_min(0).sqrt()), 2)
            torch.testing.assert_close(told, want, rtol=2e-3, atol=2e-3)
            again = r.tell(*parts, s, spp, (W, H))[0]                    # .. and folded
            torch.testing.assert_close(again.permute(2, 0, 1)[None].float(), rc.folded(told.permute(2, 0, 1)[None].float(), 2), rtol=1e-3, atol=1e-3)

    def test_the_layers_as_they_run(self):
        """The network by the calls that __call__ uses is the network by torch's operations, also where a level has an odd size."""
        torch.manual_seed(4)
        for kind in ("full", "folded", "light"):
            r = rc.Reconstructor(rc.Network(kind))
            for h, w in ((20, 28), (21, 27), (16, 16)):
                x = torch.rand((1, rc.TOLD * r.fold ** 2, h, w), device="cuda").half().to(memory_format=torch.channels_last)
                with torch.no_grad():
                    a, b = r.network.inner(x), r.network.inner(x, r._bent, r._joined)
                self.assertGreater(float(a.max()), .05)
                torch.testing.assert_close(a, b, rtol=0, atol=2e-3 * float(a.max()))

    def test_the_filter_is_the_one_on_tensors(self):
        """The networks with random weights: the image of the kernels is that of the weights written down; what is even stays even."""
        torch.manual_seed(3)
        for kind in ("full", "folded", "light"):
            net = rc.Network(kind)
            torch.nn.init.normal_(net.head.weight, std=.3)
            r = rc.Reconstructor(net)
            parts, s = lights(5), shots(4, 6)
            got = r(*parts, s, 4, (W, H))
            told, light = r.tell(*parts, s, 4, (W, H), fold=1)
            with torch.no_grad():
                weights = r.network.float()(told.permute(2, 0, 1)[None].float())
                low, high = rc.filter_by(*(light.float().view(H, W, 8).permute(2, 0, 1)[None, k:k + 3] for k in (0, 3)), weights)
            r.network.half()
            want = (low + high)[0].permute(1, 2, 0).reshape(-1, 3).double()
            self.assertGreater(float((want - sum(parts)).abs().max()), .1)
            self.assertLess(float((got - want).abs().max() / want.abs().max()), 5e-3, kind)                  # (the network runs in half precision)
            even = [torch.full_like(x, v) for x, v in zip(parts, (.5, .25, 2.))]
            torch.testing.assert_close(r(*even, s, 4, (W, H)), torch.full_like(even[0], 2.75), rtol=1e-3, atol=0)

    def test_a_network_comes_back_from_its_file(self):
        folder = Path(tempfile.mkdtemp())
        try:
            net = rc.Network("folded")
            rc.Reconstructor.save(net, folder / "net.pt", steps=3)
            parts, s = lights(7), shots(1, 8)
            torch.testing.assert_close(rc.Reconstructor(folder / "net.pt")(*parts, s, 1, (W, H)), rc.Reconstructor(net)(*parts, s, 1, (W, H)))
            with self.assertRaises(ValueError):
                rc.Reconstructor(net).tell(*(x[:15 * 15] for x in parts), s, 1, (15, 15))
        finally:
            shutil.rmtree(folder, ignore_errors=True)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class ReconstructorInTheRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_coflo_kernel_camera import KernelCameraUnderAnEnvironmentTest as Base
        Base.setUpClass()
        cls.base = Base

    @classmethod
    def tearDownClass(cls):
        cls.base.tearDownClass()
        gc.collect()

    def test_the_first_hits_and_the_image(self):
        """The camera's first hits are those of the scene; the parts of an image with the Reconstructor are those without it, to the bit."""
        from coflo.rendering.kernel_camera import KernelCamera
        a, car, how = self.base.adapter, self.base.carrier, dict(scene=self.base.kernels, material=self.base.groups.at_hit)
        camera = KernelCamera(a, car, 2, 5, shots=True, **how)
        base, records = camera.trace_first()
        plain, _ = KernelCamera(a, car, 2, 5, **how).trace_first()
        for k in ("EMIT", "L1", "open"):
            self.assertTrue(torch.equal(base[k], plain[k]), k)
        key, shade = camera.shots["key"], camera.shots["shade"].float()
        self.assertEqual((len(key), tuple(shade.shape)), (2 * camera.pixels, (2 * camera.pixels, 8)))
        self.assertGreater(int((key < 0).sum()), 0)
        hit = key >= 0
        torch.testing.assert_close(shade[hit][:, :3].norm(dim=1), torch.ones(int(hit.sum()), device="cuda"), rtol=0, atol=2e-3)
        self.assertTrue(bool((shade[hit][:, 3] > 0).all()) and bool((shade[hit][:, 4:7] >= 0).all()))
        # every record at the first hit lies at the distance that is kept for its pixel, for one of its samples
        eye = torch.as_tensor(np.asarray(a.pinhole()[0], np.float64).reshape(3), device="cuda")
        far = (records["point"].double() - eye).norm(dim=1)
        off = (shade[:, 3].view(-1, 2)[records["pixel"]].double() - far[:, None]).abs().amin(1)
        self.assertGreater(float((off < 1e-3 * far).double().mean()), .6)                                     # (the others were read behind a mirror)


if __name__ == "__main__":
    unittest.main()
