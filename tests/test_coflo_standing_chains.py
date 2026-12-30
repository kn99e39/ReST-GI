"""The chains that are kept past the shapes that stand (coflo.transport.standing_chains): after an edit they are those of a walk of all start points through the scene as it stands."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
from coflo.geometry.mesh_address import mesh_address
from coflo.physical import scene_kernel as sk
from coflo.physical.ray_kernel import ray_kernel
from coflo.transport import split_states, standing_chains
from coflo.transport.delta_chains import DeltaChains
from coflo.transport.lobes import Columns, Mirror
from coflo.transport.split_states import SplitField, StateSplit
from tests.test_coflo_light_kernels import COUNT, EVENTS, GOLD, MOVES, T, chains_apart, made, traced

DT = torch.float64
BLOCK = {"block": MOVES["block"]}                                       # (a diffuse one: no chain surface)
KEYS = "patch", "bin", "events", "u", "v", "zz", "pp", "wx", "wy", "wz", "red", "green", "blue"


def walked(chains, seed):
    """The arrivals of all start points of the kept chains, walked through the scene at its present poses: by name, in the order of their numbers."""
    s, NP, out = chains.standing, chains.carrier.NP, []
    for dealt, at in ((s.dealt, 0), (s.dealt_more, chains.count)):
        if dealt is None:
            continue
        first, weight, rows, n = dealt if len(dealt) == 4 else (*dealt, chains.count)
        run = chains.program
        rec = {k: torch.empty(n, dtype=torch.int32 if k in KEYS[:3] else torch.float32, device="cuda") for k in KEYS}
        left = torch.zeros(1, dtype=torch.int32, device="cuda")
        ends = run.struct("Ends", NP=NP, left=left, at=None, **rec)
        ray_kernel(run, "walk")(n, chains.scene.given(run), chains._hits(), chains._placed(), chains._way(seed, first=first + at, area=weight, rows=rows, patches=len(first), offset=at), chains._blank("Ways"), ends)
        waiting = torch.nonzero(rec["patch"] == -1)[:, 0]
        if len(waiting):
            run.settle(len(waiting), mesh_address(chains.carrier).given_to(run), waiting, ends)
        assert int(left) == 0
        some = torch.nonzero(rec["patch"] < NP)[:, 0]
        out.append(dict({k: x[some] for k, x in rec.items()}, at=some + at))
    return {k: torch.cat([x[k] for x in out]) for k in out[0]}


def held(chains):
    """The arrivals that the kept chains hold for the present poses, in the order of their numbers."""
    s, n = chains.standing, chains.standing.held + chains.standing.behind
    on = s.rows["patch"][:n] < chains.carrier.NP
    on[:s.held] &= s.gone[:s.held] != s.now
    rows = torch.nonzero(on)[:, 0]
    rows = rows[torch.argsort(s.rows["at"][rows])]
    return {k: s.rows[k][rows] for k in (*KEYS, "at")}


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class StandingChainsTest(unittest.TestCase):
    def chains(self, a, car, scene, **more):
        return DeltaChains(a, car, **dict(dict(events=EVENTS, count=COUNT, stand=True), **more), scene=scene)

    def same(self, chains, seed=0):
        want, have = walked(chains, seed), held(chains)
        self.assertEqual(len(want["at"]), len(have["at"]))
        for k in (*KEYS, "at"):
            self.assertTrue(torch.equal(want[k], have[k].to(want[k].dtype)), k)
        self.assertEqual(int(chains.standing.left), 0)
        # the maps, the states' part and the records are those of these arrivals
        car, run, n = chains.carrier, chains.program, len(want["at"])
        number = torch.bincount(want["patch"], minlength=car.NP).to(torch.int32)
        self.assertTrue(torch.equal(number, chains._number))
        arrivals = run.struct("Arrivals", NP=car.NP, **dict(want, at=want["at"].to(torch.int32)), gone=None, stood=0, now=0)
        level, guide, light, way, onto = chains._reconstruct(arrivals, n, number, seed)
        self.assertTrue(torch.equal(level, chains.level))
        self.assertTrue(torch.equal(guide[[0, 3]], torch.stack([chains.tables["has"], chains.tables["n"]])))
        torch.testing.assert_close(chains._onto, onto, rtol=1e-6, atol=1e-6 * float(onto.max()))
        for name, table, at, count in (("irradiance", light, guide[1], (guide[3] + 1) ** 2), ("way", way, guide[2], guide[3] ** 2)):
            mine, count = chains.tables[name], torch.where(guide[0] > 0, count, 0)
            patch = torch.repeat_interleave(torch.arange(car.NP, device="cuda"), count)
            k = torch.arange(len(patch), device="cuda") - (torch.cumsum(count, 0) - count)[patch]
            x, y = table[at[patch] + k], mine[chains.tables["offset" if name == "irradiance" else "cells"][patch] + k]
            if name == "way":
                self.assertTrue(torch.equal(x, y))
            else:
                torch.testing.assert_close(y, x, rtol=0, atol=2e-5 * float(x.max()))
        some = want["at"] % chains.standing.step == 0
        rec = chains.records
        self.assertEqual(len(rec["patch"]), int(some.sum()))
        order = lambda r, q, f: torch.sort((q.double() * torch.tensor([1., 3., 7., 11.], device="cuda", dtype=DT)).sum(1) + r.double() * 100)[0]
        self.assertTrue(torch.equal(order(rec["patch"], rec["q"], rec["flux"]), order(want["patch"][some], torch.stack([want[k][some] for k in ("u", "v", "zz", "pp")], 1), None)))
        torch.testing.assert_close(rec["flux"].double().sum(0), chains.standing.step * torch.stack([want[k][some].double().sum() for k in ("red", "green", "blue")]))

    def test_after_an_edit_the_arrivals_are_those_of_a_walk_through_the_scene(self):
        for moves in (BLOCK, MOVES):                                    # what moves is no chain surface; a mirror moves too
            a, car = made()
            scene = sk.KernelScene(a, car, loose=sorted(moves))
            chains = self.chains(a, car, scene)
            chains.trace()
            self.assertGreater(chains.standing.held, 1000)
            self.assertEqual(chains.standing.others is None, moves is BLOCK)
            self.same(chains)
            first = held(chains)
            a.place(car, moves)
            chains.trace()
            self.assertGreater(chains.standing.again, 100)
            self.assertGreater(int(chains.standing.touched.sum()), 10)
            self.assertLess(int(chains.standing.touched.sum()), int((chains._number > 0).sum()))
            self.same(chains)
            moved = held(chains)
            new = self.chains(a, car, scene).trace()                    # one that starts here
            for k, x in held(new).items():
                self.assertTrue(torch.equal(x, moved[k]), k)
            a.place(car, {k: np.eye(4) for k in moves})                 # and back
            chains.trace()
            for k, x in held(chains).items():
                self.assertTrue(torch.equal(x, first[k]), k)
            self.same(chains)

    def test_a_split_state_holds_what_the_present_records_bring(self):
        """The numbers of the lobed patches: those of what stands, and the records in which the build differs, against the projection of all records of the build."""
        a, car = made()
        scene = sk.KernelScene(a, car, loose=sorted(MOVES))
        chains = self.chains(a, car, scene)
        on = lambda *names: torch.nonzero(torch.isin(car.patch_surface, torch.tensor([car.index[k] for k in names], device="cuda")))[:, 0]
        gen, columns = torch.Generator(device="cuda").manual_seed(4), Columns.uniform(car.nz, car.nphi, 11, 7)
        columns.E = torch.rand((car.NB * 49, 45), device="cuda", generator=gen)
        mirror = Mirror(SimpleNamespace(nz=car.nz, nphi=car.nphi, shape=(3, car.NB * 121, car.NB * 49)), .01)
        back, front = on("back", "block"), on("side", "back")           # (the patches of one surface are in both parts)
        flat = torch.ones(car.NP, dtype=torch.bool, device="cuda")
        flat[on("back", "block", "side")] = False
        split = StateSplit(car, flat, [(columns, back), (mirror, front)])
        off = lambda: mock.patch.object(standing_chains, "MOST", -1)
        for moves in (None, MOVES, dict(MOVES, block=np.eye(4))):
            if moves is not None:
                a.place(car, moves)
            chains.trace()
            for events in (1, None):
                have = chains.incident(SplitField(split, 7, 7), events)
                with off():
                    want = chains.incident(SplitField(split, 7, 7), events)
                    self.assertFalse(chains.standing.bring(SplitField(split, 7, 7), events or chains.events))
                self.assertGreater(float(want.held[0].abs().max()), 0.)
                torch.testing.assert_close(have.flat, want.flat, rtol=0, atol=0)
                for x, y in zip(have.held, want.held):
                    torch.testing.assert_close(x, y, rtol=0, atol=5e-6 * float(y.abs().max()))
            brought = chains.standing._rays.many()
            self.assertGreater(brought, 20)                             # (what the mirror brings, which moves, is no part of what stands)
            with mock.patch.object(split_states, "KEPT", 0):            # (a state too large to be kept once more)
                self.assertFalse(chains.standing.bring(SplitField(split, 7, 7), chains.events))

    def test_a_shape_that_moves_for_the_first_time_is_one_that_moves_from_then_on(self):
        a, car = made()
        scene = sk.KernelScene(a, car)
        chains = self.chains(a, car, scene)
        chains.trace()
        self.assertEqual((chains.standing.again, chains.standing.more), (0, 0))         # nothing moved yet
        self.same(chains)
        a.place(car, BLOCK)
        chains.trace()
        self.assertGreater(chains.standing.again, 100)
        self.same(chains)

    def test_little_room_grows(self):
        a, car = made()
        scene = sk.KernelScene(a, car, loose=sorted(MOVES))
        chains = self.chains(a, car, scene)
        chains.standing.room = 64
        chains.trace()
        a.place(car, MOVES)
        chains.trace()
        self.assertGreater(chains.standing.room, 64)
        self.same(chains)
        want = held(chains)
        a.place(car, {k: np.eye(4) for k in MOVES})
        chains.trace()
        chains.standing.lanes = 3                                       # (as if next to nothing had been walked again at the trace before)
        a.place(car, MOVES)
        chains.trace(wait=False)
        self.assertEqual(chains.standing.again, 3)
        chains.settle()
        self.assertGreater(chains.standing.again, 100)
        self.same(chains)
        for k, x in held(chains).items():
            self.assertTrue(torch.equal(x, want[k]), k)

    def test_the_flux_is_that_of_chains_that_are_traced_anew(self):
        a, car = made()
        scene = sk.KernelScene(a, car, loose=sorted(MOVES))
        a.place(car, MOVES)
        seeds = range(8)
        old, new = traced(self.chains(a, car, scene, stand=False), seeds), traced(self.chains(a, car, scene), seeds)
        d = chains_apart(old, new)
        for key in ("total", "one", "two"):
            self.assertLess(abs(d[key]), 3.5, (key, d))
        for key in ("per", "maps"):
            self.assertLess(d[key], d[key + " noise"], (key, d))

    def test_what_cannot_be_kept_is_traced_anew(self):
        sheet = dict(type="rectangle", to_world=T.translate([-2, 0, 1.5]) @ T.rotate([0, 1, 0], 90) @ T.scale([1.5, 2, 1]), bsdf=GOLD)
        a, car = made(side=sheet)                                       # a chain surface without pieces
        chains = self.chains(a, car, sk.KernelScene(a, car))
        chains.trace()
        self.assertIsNone(chains.standing.held)
        self.assertGreater(chains.arrivals, 1000)
        chains = self.chains(a, car, None)                              # no scene for kernels
        chains.trace()
        self.assertGreater(chains.arrivals, 1000)


if __name__ == "__main__":
    unittest.main()
