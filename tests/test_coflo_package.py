"""Regression coverage for the root package and the frozen implementations."""

import importlib
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from coflo.geometry.convex import Domain, Rigid, normalize, rot_y
from coflo.materials import dielectric
from coflo.rendering.dielectric import smooth_chain
from coflo.transport.dielectric import propagate_atoms
from coflo.transport.lattice import HatLattice
from coflo.transport.moments import decode_moments, encode_moments
from coflo.transport.state import BoundaryAtoms


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def legacy(name, *directories):
    for directory in reversed(directories):
        path = str(EXPERIMENTS / directory)
        if path not in sys.path:
            sys.path.insert(0, path)
    return importlib.import_module(name)


def incoming(domain, device):
    origins = torch.tensor([[0, 0, -1], [.1, 0, -1], [.25, 0, -1]], dtype=torch.float64, device=device)
    direction = normalize(torch.tensor([[0, 0, 1], [.02, 0, 1], [.01, 0, 1]], dtype=torch.float64, device=device))
    hit, distance, face = domain.enter(origins, direction)
    if not bool(hit.all()):
        raise AssertionError("Regression rays must enter the test domain")
    return origins, BoundaryAtoms(origins + distance[:, None] * direction, face, direction, torch.ones_like(origins))


class PackageTests(unittest.TestCase):
    def test_torch_imports_are_independent_of_experiments(self):
        code = (
            "import sys; "
            "from coflo.transport.dielectric import propagate_atoms; "
            "from coflo.materials.dielectric import LearnK; "
            "from coflo.rendering.dielectric import smooth_chain; "
            "assert not any(id in sys.modules for id in ('geom121', 'optics128', 'compose130', 'scene130a')); "
            "assert 'mitsuba' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)

    def test_boundary_state_and_rigid_transform(self):
        domain = Domain("sphere", [("ball", (0, 0, 0), .3)], sigma_a=(.2, .3, .5))
        _, state = incoming(domain, "cpu")
        transform = Rigid(rot_y(.4), (.1, -.5, .2))
        torch.testing.assert_close(transform.to_local_p(transform.to_world_p(state.position)), state.position)
        torch.testing.assert_close(transform.to_local_d(transform.to_world_d(state.direction)), state.direction)

        response = dielectric.PhysK(domain)
        exits = []
        ledger = propagate_atoms(domain, response, state, None, exits.append)
        self.assertGreater(len(exits), 2)
        self.assertLess(ledger.report()["closure_rel"], 1e-12)
        truncated = propagate_atoms(domain, response, state, None, lambda _: None, max_internal_hits=0)
        self.assertEqual(truncated.orders, 0)
        self.assertGreater(float(truncated.trapped.sum()), 0.0)


class DielectricParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        legacy("common130", "ecro_mch130")
        cls.optics = legacy("optics128")
        cls.original = legacy("response130")
        cls.compose = legacy("compose130")
        cls.device = cls.optics.DEV

    def domains(self, alpha, sigma=(0.0, .4, 1.0)):
        cons = [("ball", (0, 0, 0), .3)]
        return (Domain("glass", cons, alpha=alpha, sigma_a=sigma, device=self.device),
                self.optics.Domain("glass", cons, alpha=alpha, sigma_a=sigma))

    def test_source_packets_match_wl130(self):
        for alpha in (0.0, .1):
            with self.subTest(alpha=alpha):
                domain, old = self.domains(alpha)
                _, state = incoming(domain, self.device)
                actual = []
                expected = []
                seed = lambda: torch.Generator(device=self.device).manual_seed(13001)
                result = propagate_atoms(domain, dielectric.PhysK(domain), state, seed(), actual.append)
                sink = SimpleNamespace(put=lambda fam, order, p, d, f, tir=None, face=None: expected.append((p, d, f, face)))
                replay = self.compose.compose_atoms(
                    SimpleNamespace(dom=old), self.original.PhysK(old), sink,
                    state.position, state.face, state.direction, state.flux, seed(),
                )
                self.assertEqual(len(actual), len(expected))
                for batch, outputs in zip(actual, expected, strict=True):
                    for a, b in zip((batch.atoms.position, batch.atoms.direction, batch.atoms.flux, batch.atoms.face),
                                    outputs, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(result.exit, replay.exit, rtol=0, atol=0)

    def test_moment_codec_matches_wl128_projection(self):
        port_api = legacy("ports128")
        arm_api = legacy("arms128")
        domain, old = self.domains(0.0)
        _, incoming_atoms = incoming(domain, self.device)
        atoms = BoundaryAtoms(incoming_atoms.position, incoming_atoms.face, -incoming_atoms.direction, incoming_atoms.flux)
        ports = port_api.Ports(old)
        lat = HatLattice(3, 3)
        old_lat = port_api.Lattice(3, 3)
        m = encode_moments(ports, lat, atoms, direction_bins=port_api.NB, side=1)
        old_m = arm_api.encode(ports, old_lat, atoms.position, atoms.face, atoms.direction, atoms.flux, 1)
        torch.testing.assert_close(m, old_m, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(m.sum(0), atoms.flux.sum(0), rtol=1e-12, atol=1e-12)
        patch_id, direction_id, coordinates, _ = ports.coords(atoms.position, atoms.face, atoms.direction, 1)
        cells = patch_id * port_api.NB + direction_id
        torch.testing.assert_close(lat.density(m, cells, coordinates), old_lat.density(m, cells, coordinates))
        seed = lambda: torch.Generator(device=self.device).manual_seed(42)
        out = decode_moments(ports, lat, old_m, 64, seed(), direction_bins=port_api.NB, side=1)
        old_out = arm_api.decode(ports, old_lat, old_m, 64, seed(), 1)
        for a, b in zip((out.position, out.face, out.direction, out.flux), old_out, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_checkpoint_and_camera_chain_match_wl130a(self):
        checkpoint = ROOT / "results/mch130/stageT/C2_SMOOTH_seed13001.pt"
        if not checkpoint.is_file() or not torch.cuda.is_available():
            self.skipTest("CUDA and the frozen smooth dielectric checkpoint are required")
        previous_camera = legacy("camopt130a", "ecro_cam130a")
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        a = dielectric.Net(False).to(self.device)
        b = self.original.Net(False).to(self.device)
        a.load_state_dict(state)
        b.load_state_dict(state)
        domain, old = self.domains(0.0)
        origin, packets = incoming(domain, self.device)
        x, residual, calls = smooth_chain(domain, {"C2": dielectric.LearnK(domain, a)}, origin, packets.direction)
        y, ref_residual, ref_calls = previous_camera.smooth_chain(
            SimpleNamespace(dom=old), {"C2": self.original.LearnK(old, b)}, origin, packets.direction,
        )
        self.assertEqual(calls, ref_calls)
        for u, v in zip(x.cat()[:5], y.cat()[:5], strict=True):
            torch.testing.assert_close(u, v, rtol=0, atol=0)
        torch.testing.assert_close(x.cat()[-1]["C2"], y.cat()[-1]["C2"], rtol=0, atol=0)
        torch.testing.assert_close(residual["C2"], ref_residual["C2"], rtol=0, atol=0)


class PathTracerParityTests(unittest.TestCase):
    def test_fixture_camera_outputs_match_wl138b(self):
        trained = ROOT / "results/coflo138b/primary"
        if not torch.cuda.is_available() or not all((trained / f"{k}.npz").is_file() for k in ("coat", "surface", "medium")):
            self.skipTest("CUDA and the frozen WL138B material checkpoints are required")
        import mitsuba as mi
        mi.set_variant("cuda_ad_rgb")
        from coflo.lighting.sources import MitsubaSources, PointSources
        from coflo.materials.coating import CoatingKernel
        from coflo.materials.conditioning import decode_coat, decode_medium
        from coflo.materials.medium import SphereBoundaryKernel
        from coflo.materials.surface import BoundSurfaces, ConductorKernel, DiffuseKernel, VisibilityKernel
        from coflo.rendering.film import render_frame

        replay = legacy("render", "ecro_material138b")
        previous_surface = legacy("conditioned130", "ecro_mch130")
        previous_sources = legacy("transport138b", "ecro_mch130")
        old_size = replay.P["resolution"]
        replay.P["resolution"] = 24
        try:
            cases = (("coat", 3, lambda: replay.fixtures.coat("test83_iid_1_L2")),
                     ("medium", 6, lambda: replay.fixtures.tour("sss", 0)),
                     ("area", 8, lambda: replay.fixtures.area("baseline")))
            for label, depth, make in cases:
                with self.subTest(fixture=label):
                    old = make()
                    with (
                        patch.multiple(previous_surface, CoatingKernel=CoatingKernel, BoundSurfaces=BoundSurfaces,
                                       ConductorKernel=ConductorKernel, DiffuseKernel=DiffuseKernel, VisibilityKernel=VisibilityKernel),
                        patch.multiple(previous_sources, MitsubaSources=MitsubaSources, PointSources=PointSources,
                                       SphereBoundaryKernel=SphereBoundaryKernel),
                        patch.multiple(replay.fixtures, decode_coat=decode_coat, decode_medium=decode_medium),
                    ):
                        item = make()
                    actual = render_frame(
                        item.scene, item.bind, item.source, item.rays, resolution=24, spp=4, seed=138801, depth=depth,
                        sphere=getattr(item, "sphere", None), sphere_ptr=getattr(item, "sphere_ptr", None),
                        finite=getattr(item, "finite", False),
                    )
                    expected, _ = replay.render_frames(old, depth, 4, [138801])
                    self.assertTrue(np.isfinite(actual).all())
                    self.assertGreater(float(actual[..., :4, :].sum()), 0.0)
                    np.testing.assert_allclose(actual, expected[0], rtol=1e-5, atol=1e-6)
        finally:
            replay.P["resolution"] = old_size
