"""The Reconstructor (coflo.rendering.reconstructor): its kernels against the same on tensors, its networks, the scene that one belongs to, and its place behind the first-hit camera, by default and on request."""
import gc
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
    key = key[:, :, :4]                                                 # (of more than four samples the first four speak for a pixel)
    at = lambda i, n: torch.where(i < 0, -i, torch.where(i >= n, 2 * n - 2 - i, i))
    y, x = at(torch.arange(H, device="cuda") + dy, H), at(torch.arange(W, device="cuda") + dx, W)
    return ((key[:, :, :, None] == key[y][:, x][:, :, None]) & (key[:, :, :, None] >= 0)).double().mean((2, 3))


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class ReconstructorTest(unittest.TestCase):
    def test_what_the_network_is_told(self):
        parts, r = lights(1), rc.Reconstructor(rc.Network("folded"))
        for spp in (1, 2, 3, 4, 6):                                      # (6: told as an image of 4, the most that the networks are trained with)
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
                              mean(shade[..., :3]), mean(shade[..., 3:4]) / 5, torch.full_like(low[..., :1], np.log2(min(spp, 4)) / 11), albedo, (mean(bright(shade[..., 4:7]) ** 2) - bright(albedo) ** 2).clamp_min(0).sqrt()), 2)
            torch.testing.assert_close(told, want, rtol=2e-3, atol=2e-3)
            again = r.tell(*parts, s, spp, (W, H))[0]                    # .. and folded
            torch.testing.assert_close(again.permute(2, 0, 1)[None].float(), rc.folded(told.permute(2, 0, 1)[None].float(), 2), rtol=1e-3, atol=1e-3)

    def test_what_a_network_of_samples_is_told(self):
        """The light under the scene's pixel filter, a tent of two pixels' width, and the numbers about how the samples lie apart, against sums over all pairs of a pixel and a sample; light below 0 as the camera can leave it."""
        r = rc.Reconstructor(rc.Network("full", told=rc.SAMPLED))
        self.assertTrue(r.by_samples)
        ys, xs = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
        bright = lambda x: torch.log1p((x * torch.tensor([.2126, .7152, .0722], dtype=torch.float64, device="cuda")).sum(-1).clamp_min(0))
        for spp in (1, 4):
            gen, s = torch.Generator(device="cuda").manual_seed(spp), shots(spp, spp)
            emit, direct, state = (4 * torch.rand((H * W * spp, 3), generator=gen, dtype=torch.float64, device="cuda") ** 4 - low for low in (0, .05, 0))
            place = torch.rand((H * W * spp, 2), generator=gen, device="cuda").half().float()                        # (as the kernel keeps it: a sample at the tent's very edge would else count for one and not for the other)
            mean = lambda x: x.view(H * W, spp, 3).mean(1)
            told, light = r.tell(mean(emit), mean(direct), mean(state), s, spp, (W, H), samples=dict(EMIT=emit, L1=direct, H=state, place=place))
            told, light = told.view(H, W, -1).double(), light.view(H, W, 8)[..., :6].double()
            at = torch.stack((xs, ys), 2).view(-1, 1, 2) + place.view(H * W, spp, 2).double()                       # where the rays go through, in pixels
            middle = torch.stack((xs, ys), 2).view(-1, 1, 2) + .5
            w = (1 - (at.view(1, -1, 2) - middle).abs()).clamp_min(0).prod(2)                                       # [pixels, samples]
            per = w / w.sum(1, keepdim=True)
            low, high = per @ (emit + direct), per @ state
            torch.testing.assert_close(light.view(-1, 6), torch.cat((low, high), 1), rtol=2e-3, atol=2e-3)
            b, h = bright(emit + direct), bright(state)
            apart = lambda v: (per @ v ** 2 - (per @ v) ** 2).clamp_min(0).sqrt()
            own = b.view(H * W, spp)
            top = torch.where(w > 0, b[None], torch.zeros_like(b)[None]).amax(1)
            want = torch.stack((*torch.log1p(mean(emit + direct).clamp_min(0)).unbind(1), apart(b), ((own ** 2).mean(1) - own.mean(1) ** 2).clamp_min(0).sqrt(), apart(h), (per ** 2).sum(1) * spp, top - per @ b), 1)
            torch.testing.assert_close(told[..., 24:].reshape(-1, 8), want, rtol=5e-3, atol=5e-3)
            torch.testing.assert_close(told[..., :6].reshape(-1, 6), torch.log1p(torch.cat((low, high), 1).clamp_min(0)), rtol=3e-3, atol=3e-3)
            plain = rc.Reconstructor(rc.Network("full")).tell(mean(emit), mean(direct), mean(state), s, spp, (W, H))[0].view(H, W, -1)
            self.assertTrue(torch.equal(told[..., 6:24].half(), plain[..., 6:24]))                                 # what it is told of the first hits does not change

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

    def test_the_images_that_it_is_for(self):
        """Down to 9 x 9 pixels the image is one of numbers; what is smaller, whose borders could not be mirrored, is refused."""
        r, half = rc.Reconstructor(rc.Network("full")), rc.Reconstructor(rc.Network("folded"))
        parts, s = lights(9), shots(1, 10)
        for w, h in ((9, 9), (9, 16), (33, 10)):
            n = w * h
            x = r(*(p[:n] for p in parts), dict(key=s["key"][:n], shade=s["shade"][:n]), 1, (w, h))
            self.assertTrue(r.fits((w, h)) and bool(torch.isfinite(x).all()))
            self.assertGreater(float(x.min()), 0)
        with self.assertRaisesRegex(ValueError, "at least 9 x 9"):
            r(*(p[:8 * 20] for p in parts), s, 1, (20, 8))
        self.assertEqual([r.fits((20, 8)), r.fits((20, 20), rc.MOST), r.fits((20, 20), rc.MOST + 1), half.fits((20, 21)), half.fits((20, 22))], [False, True, False, False, True])

    def test_the_networks_that_are_kept(self):
        """Every file in ``networks`` is one of a Network and carries the mark of a scene."""
        files = sorted(rc.NETWORKS.iterdir())
        self.assertGreater(len(files), 0)
        for file in files:
            self.assertRegex(file.name, r"^[a-z0-9_]+_[0-9a-f]{16}\.pt$")
            kept = torch.load(file, map_location="cpu", weights_only=True)
            rc.Network(kept["kind"], kept.get("told", rc.TOLD)).load_state_dict(kept["state"])
            self.assertTrue(all(x.dtype == torch.float16 and bool(torch.isfinite(x).all()) for x in kept["state"].values()))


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
        # .. and the light left sample by sample: the same image, its samples' means the pixels', every place within its pixel
        own = KernelCamera(a, car, 2, 5, shots=True, apart=True, **how)
        again, _ = own.trace_first()
        self.assertTrue(torch.equal(own.shots["key"], key) and torch.equal(own.shots["shade"].float()[key >= 0][:, :7], shade[key >= 0][:, :7]))      # (nothing is written where a ray meets nothing)
        for k in ("EMIT", "L1"):
            torch.testing.assert_close(again[k], plain[k], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(own.samples[k].view(-1, 2, 3).mean(1), plain[k], rtol=1e-12, atol=1e-12)
        self.assertEqual(tuple(own.samples["place"].shape), (2 * own.pixels, 2))
        self.assertTrue(0 <= float(own.samples["place"].min()) and float(own.samples["place"].max()) <= 1)
        self.assertGreater(float(own.samples["place"].std(0).min()), .25)                                     # (even over the pixel: .289)
        # every record at the first hit lies at the distance that is kept for its pixel, for one of its samples
        eye = torch.as_tensor(np.asarray(a.pinhole()[0], np.float64).reshape(3), device="cuda")
        far = (records["point"].double() - eye).norm(dim=1)
        off = (shade[:, 3].view(-1, 2)[records["pixel"]].double() - far[:, None]).abs().amin(1)
        self.assertGreater(float((off < 1e-3 * far).double().mean()), .6)                                     # (the others were read behind a mirror)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class ReconstructorByDefault(unittest.TestCase):
    """The renderer takes the network that is kept for its scene, and none where there is none."""

    @classmethod
    def setUpClass(cls):
        from tests.test_coflo_first_hit_tracer import FirstHitTracerTest as Base
        Base.setUpClass()
        cls.base, cls.folder = Base, Path(tempfile.mkdtemp())
        torch.manual_seed(5)
        net = rc.Network("full")
        torch.nn.init.normal_(net.head.weight, std=.3)
        cls.file = cls.folder / f"small_scene_{rc.mark(Base.carrier)}.pt"
        rc.Reconstructor.save(net, cls.file)

    @classmethod
    def tearDownClass(cls):
        cls.base.tearDownClass()
        shutil.rmtree(cls.folder, ignore_errors=True)
        gc.collect()

    def test_the_mark_is_that_of_the_scene(self):
        """The same after an edit, with other patches and other direction bins; another one for a scene with another shape."""
        from coflo.geometry.surfaces import SurfaceCarrier
        from coflo.physical.mesh_scene import MeshSceneAdapter
        from tests.test_coflo_first_hit_tracer import EDIT, REST
        a, car = self.base.adapter, self.base.carrier
        mine = rc.mark(car)
        a.place(car, EDIT)
        self.assertEqual(rc.mark(car), mine)
        a.place(car, REST)
        coarse = SurfaceCarrier(MeshSceneAdapter(self.base.scene, 1.1, mesh=dict(partition="atlas")).specs, nz=2, nphi=8, device="cuda")
        self.assertNotEqual((coarse.NP, coarse.NB), (car.NP, car.NB))
        self.assertEqual(rc.mark(coarse), mine)
        self.assertNotEqual(rc.mark(SurfaceCarrier(a.specs[1:], device="cuda")), mine)

    def test_the_image_goes_through_the_network_of_the_scene(self):
        renderer = self.base.renderer
        with mock.patch.object(rc, "NETWORKS", self.folder):
            r, never = renderer(), renderer(reconstructor=None)
            by_dr_jit = renderer(tracer="mitsuba")
        for x in (r, never, by_dr_jit):
            x.update()
        self.assertEqual((r.unreconstructed, never.reconstructor, by_dr_jit.reconstructor), ("", None, None))
        self.assertIn("Mitsuba was asked for", by_dr_jit.unreconstructed)
        (image, parts), (plain, same_parts) = r.image(4, 3), r.image(4, 3, reconstructor=None)
        self.assertEqual((parts["reconstructed"], same_parts["reconstructed"]), (True, False))
        near = lambda a, b: torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)                             # (two passes add the records of a pixel up in another order)
        for k in ("EMIT", "L1", "H", "open"):
            near(parts[k], same_parts[k])                                                                      # what was traced stays as it is
        self.assertTrue(torch.equal(plain, same_parts["EMIT"] + same_parts["L1"] + same_parts["H"]))
        self.assertGreater(float((image - plain).abs().max()), .01 * float(plain.max()))
        close = lambda a, b: self.assertLess(float((a - b).abs().max()), .003 * float(plain.max()))            # (.. and the network runs in half precision)
        close(image, r.image(4, 3, reconstructor=rc.Reconstructor(self.file))[0])
        close(plain, never.image(4, 3)[0])
        # rays that were sent off ahead for a view are those of its image
        r.update(view=dict(spp=4, seed=3))
        close(r.image(4, 3)[0], image)
        # .. and what it is not for: too many samples, a tiny view, a camera that Mitsuba traces
        self.assertFalse(r.image(rc.MOST + 1, 3)[1]["reconstructed"])
        import copy
        view = copy.copy(self.base.adapter)
        view.resolution = (8, 12)
        self.assertFalse(r.image(1, 3, adapter=view)[1]["reconstructed"])
        self.assertFalse(by_dr_jit.image(1, 3)[1]["reconstructed"])
        with self.assertRaisesRegex(ValueError, "does not keep what the Reconstructor asks"):
            by_dr_jit.image(1, 3, reconstructor=r.reconstructor)
        with self.assertRaisesRegex(ValueError, "does not keep what the Reconstructor asks"):
            renderer(tracer="mitsuba", reconstructor=self.file)

    def test_a_scene_without_a_network(self):
        r = self.base.ours
        self.assertEqual((r.reconstructor, r.unreconstructed), (None, "no network was trained on this scene"))
        r.update()
        image, parts = r.image(1, 3)
        self.assertFalse(parts["reconstructed"])
        self.assertTrue(torch.equal(image, parts["EMIT"] + parts["L1"] + parts["H"]))


if __name__ == "__main__":
    unittest.main()
