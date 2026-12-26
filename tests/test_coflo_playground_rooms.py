"""GPU tests of the Playground's rooms on the CoFLO backend: what is made once per scene does not depend on where the
objects stand, and a state updated after an edit is the state built from nothing at the same poses (up to what the generator's
kept factors may be off by, where they are kept). They need the rooms'
learned components (scenes.components) and are left out without them."""

import copy
import unittest

import torch

from coflo_playground import scenes

CUDA = torch.cuda.is_available()


def moved(config, **steps):
    """A copy of a room's configuration with objects moved: name=(dx, dy, dz[, turn in degrees])."""
    out = copy.deepcopy(config)
    for name, step in steps.items():
        out[name]["pos"] = [p + d for p, d in zip(out[name]["pos"], step)]
        if len(step) > 3:
            out[name]["yaw"] = out[name]["yaw"] + step[3]
    return out


@unittest.skipUnless(CUDA, "needs a GPU")
class TestMaterialOfASurface(unittest.TestCase):
    def test_it_does_not_depend_on_what_stands_on_the_surface(self):
        room = scenes.make("near", 32, "inplace", "atlas")
        car, gen = room.car, torch.Generator(device="cuda").manual_seed(3)
        patch = torch.arange(car.NP, device="cuda").repeat_interleave(64)
        q = torch.rand((len(patch), 4), dtype=torch.float64, device="cuda", generator=gen)
        group, scale = room.group_scale()(patch, q)
        self.assertTrue(bool((scale == 1).all()))
        # the lookup by a ray gives the same groups, except where an object stands on the floor or touches it
        traced = room.scenes_b.group_scale_fn(room.fx, car)(patch, q)[0]
        other = torch.unique(patch[group != traced])
        self.assertGreater(len(other), 0)
        p, _, _ = car.rays(patch, torch.zeros_like(patch), q)
        self.assertLess(float(p[group != traced][:, 2].max()), 2e-3)
        # the same groups after the box is lifted off the floor and the sphere is rolled away
        config = moved(room.config(), boxB=(0., 0., .4, 25.), sphere=(-.2, .1, 0.))
        self.assertTrue(room.validate(config)[0], room.validate(config)[1])
        room.apply(config)
        self.assertTrue(torch.equal(room.group_scale()(patch, q)[0], group))


@unittest.skipUnless(CUDA, "needs a GPU")
class TestUpdatedState(unittest.TestCase):
    EDITS = dict(near=dict(boxB=(-.1, .0, .3, 20.), sphere=(.1, .05, 0.), light0=(-.1, 0., .1)),
                 cushion=dict(cushion=(.1, 0., 0., 25.), cube=(-.1, .1, 0., 30.)),
                 area=dict(object=(.08, .05, -.05), light0=(-.05, 0., .05)))

    def run_room(self, name, tolerance, factors="new"):
        """The state after an edit against the one built from nothing. factors: what the updated build does with the generator's factors."""
        from coflo_playground.backend_coflo import CofloBackend
        from coflo_playground.engine import PRESETS, Settings
        settings = Settings(resolution=32, **PRESETS["draft"])
        build = lambda b: b.build(settings, 5, 0, lambda: False, lambda s: None)
        states = []
        for carried in (True, False):
            try:
                b = CofloBackend(name, 32, readout="first", factors=factors if carried else "new")
            except (FileNotFoundError, OSError) as e:
                self.skipTest(f"learned components of the room are missing: {e}")
            if carried:
                build(b)
            config = moved(b.config(), **self.EDITS[name])
            self.assertTrue(b.validate(config)[0], b.validate(config)[1])
            b.apply_scene(config)
            build(b)
            if carried and factors == "kept":
                report = b._kept["factors"].report()
                self.assertTrue(0 < report["renewed"] < report["patches"], report)
            states.append(b.T_dev.cpu())
            b.drop_state()
            del b
        self.assertEqual(states[0].shape, states[1].shape)
        difference = float((states[0] - states[1]).norm() / states[1].norm())
        self.assertLess(difference, tolerance)

    def test_a_room_with_boxes_a_sphere_and_glossy_surfaces(self):
        self.run_room("near", 1e-4)

    def test_a_room_with_meshes(self):
        self.run_room("cushion", 1e-4)

    def test_a_room_whose_lobed_patches_are_all_chain_surfaces(self):
        """The area-light room: the first response of a build leaves the chain surfaces out, and no lobed patch is left that sends to the first coupling."""
        self.run_room("area", 1e-4)

    def test_kept_factors_of_the_generator(self):
        self.run_room("near", 5e-3, "kept")


if __name__ == "__main__":
    unittest.main()
