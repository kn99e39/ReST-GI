"""Focused checks of the canonical optical-room entry points."""

import unittest

import numpy as np
import torch

from coflo.geometry.convex import Domain, Rigid
from coflo.geometry.optical_room import OpticalRoom
from coflo.geometry.ports import Face, Ports
from coflo.materials.boundary_training import train_boundary
from coflo.materials.dielectric import PhysK
from coflo.rendering.optical_room import read_room
from coflo.transport.optical_room import solve_optical_room


class OpticalRoomTests(unittest.TestCase):
    def test_camera_readout_does_not_mutate_or_rebuild_transport_state(self):
        dome = Domain('fixture', [('ball', (0., 0., 0.), .3)])
        ports = Ports(dome, [Face('sphere', 8, 4, r=.3)])
        emitter = {'pos': [-.4, 1.55, .3], 'L': [60., 60., 60.]}
        room = OpticalRoom(dome, Rigid(t=(0., .45, 0.)), ports, (emitter,), .15, ((.5, .5, .5),) * 5)
        state = solve_optical_room(room, emitter, {'physical': PhysK(dome)}, {'physical': [42]},
                                   family='FIX', samples_per_half=256, source_seed=42, halves=1)
        receiver = state.receivers['physical']
        saved = receiver.families.clone()
        self.assertGreater(state.atom_counts['physical'], 0)
        self.assertGreater(float(receiver.families.sum()), 0)
        self.assertLess(state.ledgers['physical'].report()['closure_rel'], 1e-12)
        field = {'physical': {'fix': receiver.float32_irradiance()[0][0].double()}}
        cameras = [{'o': [x, 1.1, 2.1], 't': [0., .45, 0.], 'fov': 45.} for x in (-.45, .55)]
        views = [read_room(room, cam, 20, field, 4, 4, 180)[0]['physical']['fix'] for cam in cameras]
        self.assertTrue(all(np.isfinite(v).all() and v.sum() > 0 for v in views))
        self.assertFalse(np.array_equal(*views))
        torch.testing.assert_close(receiver.families, saved, rtol=0, atol=0)

    def test_training_exercises_smooth_and_rough_boundary_paths(self):
        for rough, count in ((False, 9858), (True, 10508)):
            with self.subTest(rough=rough):
                model, record = train_boundary(rough, 13001, 128, 32, 8, batch=16, M=8)
                self.assertFalse(model.training)
                self.assertEqual(record['n_params'], count)
                self.assertTrue(np.isfinite(record['hist'][-1]['val']))


if __name__ == '__main__':
    unittest.main()
