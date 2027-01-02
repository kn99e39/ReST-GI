"""The fixed samples of the relation behind arguments (ClusterRelation(segments=, rays=, partial=), worklog 174), on the room of test_coflo_cluster_relation: the default is the program without a define and gives what
the code before these arguments gave, to the bit; the finer sets hold the coarser ones (the first sixteen segments of a link and the first sixteen rays of a bin are the default's); an update leaves what a new start
finds with them; ``partial`` asks the other segments only of links that the first sixteen see in part."""
import gc
import hashlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.physical import scene_kernel                                 # noqa: E402
from coflo.physical.scene_kernel import KernelScene                     # noqa: E402
from coflo.transport.cluster_relation import ClusterRelation            # noqa: E402
from coflo.transport.exposure import scene_exposure                     # noqa: E402
from tests.test_coflo_cluster_relation import room, shift               # noqa: E402

# What the relation of this room was before the arguments (commit eba26ba3), by the device that computed it: sha256 over its links (receiver by receiver, the seven numbers that are kept), entries, fans,
# clear cells and what the light of the links counts for. (A device that is not named here has no such record: the test then says so and checks the rest.)
BEFORE = {"NVIDIA GeForce RTX 5080": "efed592e7cec496b095cbff383e017169b2264dfb1869461cadc143cfe129fd5"}     # (experiments/coflo174/room.py on a copy of eba26ba3)


def digest(rel):
    links = rel.links[:rel.held]
    links = links[torch.argsort(links[:, 0].long() * rel.clusters.N + links[:, 1].long())][:, :7]
    h = hashlib.sha256()
    for x in (links, rel.data[:rel.count], rel.fans[:rel.count], rel.clear, rel.used, rel.laid[rel.used[0, :rel.P]]):
        h.update(x.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class RelationSamplesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.adapter, cls.carrier = room(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.adapter = cls.carrier = None
        cls.folder.cleanup()
        gc.collect()

    def tearDown(self):
        self.put()

    def put(self, **poses):
        rest = {s.shape_id: np.eye(4) for s in self.carrier.specs}
        self.adapter.place(self.carrier, dict(rest, **poses))

    def relation(self, loose=(), **settings):
        scene = KernelScene(self.adapter, self.carrier, loose=loose)
        return ClusterRelation(scene, self.carrier, exposure=scene_exposure(self.adapter, self.carrier), **settings)

    def keyed(self, rel):
        """{(receiver, sender, direction): row} of a relation's links."""
        links = rel.links[:rel.held].cpu().numpy()
        return {(int(a), int(b), int(c)): k for k, (a, b, c) in enumerate(links[:, :3])}

    def test_the_default_is_the_program_that_it_was_and_gives_what_it_gave(self):
        rel, named = self.relation(), self.relation(segments=16, rays=16)
        self.assertIs(rel.program, named.program)
        self.assertFalse([o for o in rel.program.options if "LINK_SEGMENTS" in o or "BIN_RAYS" in o])
        self.assertIsNone(rel.masks)
        self.assertEqual(digest(rel), digest(named))
        before = BEFORE.get(torch.cuda.get_device_name())
        if before is None:
            self.skipTest(f"no record of the relation before the arguments on {torch.cuda.get_device_name()}: {digest(rel)} now")
        self.assertEqual(digest(rel), before)

    def test_bad_numbers_are_refused(self):
        for settings in (dict(segments=48), dict(rays=32), dict(partial=True), dict(segments=512)):
            with self.assertRaises(ValueError):
                self.relation(**settings)

    def test_the_finer_segments_hold_the_sixteen(self):
        """A link of the default is a link of every finer set, whose first sixteen segments say what the default's say; the first 64 of 256 say what 64 say; and a link brings the share of all its segments that pass.
        (Every set of segments or rays is a program of its own, compiled once: the test keeps to few of them.)"""
        coarse, found = self.relation(), {}
        for segments in (64, 256):
            found[segments] = fine = self.relation(segments=segments)
            self.assertEqual(tuple(fine.masks.shape[1:]), (3 * segments // 32,))
            mine, theirs = self.keyed(coarse), self.keyed(fine)
            self.assertTrue(set(mine) <= set(theirs))
            self.assertGreater(len(mine), 100)
            rows = torch.tensor([theirs[k] for k in mine], device="cuda")
            a, b = coarse.links[:coarse.held][torch.tensor(list(mine.values()), device="cuda")], fine.links[:fine.held][rows]
            self.assertTrue(torch.equal(a[:, :5], b[:, :5]))                                       # the nodes, the directions, the distance
            masks = fine.masks[:fine.held][rows].view(len(rows), 3, -1)
            self.assertTrue(torch.equal((a[:, 5] >> 16) & 0xffff, masks[:, 0, 0] & 0xffff))        # the sixteen that face each other
            self.assertTrue(torch.equal(a[:, 5] & 0xffff, masks[:, 1, 0] & 0xffff))                # .. and those that pass
            counts = fine.segment_counts()
            self.assertEqual(tuple(counts.shape), (fine.held, 2, (segments // 16).bit_length()))
            self.assertTrue(torch.equal(counts[rows][:, :, 0], coarse.segment_counts()[torch.tensor(list(mine.values()), device="cuda")][:, :, 0]))
            whole = fine.links[:fine.held]
            self.assertTrue(torch.equal(counts[:, 0, -1], (whole[:, 5] >> 16) & 0xffff) and torch.equal(counts[:, 1, -1], whole[:, 5] & 0xffff))
            coef, reach = whole[:, 6].view(torch.float32), whole[:, 4].view(torch.float32)
            share = counts[:, 1, -1].float() / counts[:, 0, -1].float().clamp_min(1)
            self.assertLess(float((coef - reach * share).abs().max() / reach.max()), 1e-6)
            self.assertTrue(bool((counts[:, 1, -1] <= counts[:, 0, -1]).all()) and bool((counts[:, 0, -1] <= segments).all()))
            # a link that no segment of the finer set passes is not kept; some pass none of the sixteen and are kept
            self.assertTrue(bool((counts[:, 1, -1] > 0).all()))
        a, b = self.keyed(found[64]), self.keyed(found[256])
        rows = [(a[k], b[k]) for k in a if k in b]
        self.assertEqual(len(rows), len(a))
        rows = torch.tensor(rows, device="cuda")
        self.assertTrue(torch.equal(found[64].segment_counts()[rows[:, 0]], found[256].segment_counts()[rows[:, 1]][:, :, :3]))
        # more segments see more of what is seen in part: the sets do not say the same of every link
        counts = found[256].segment_counts()
        self.assertTrue(bool((counts[:, 1, 0] * 16 != counts[:, 1, -1]).any()))

    def test_the_finer_rays_hold_the_sixteen(self):
        """The first sixteen rays of every bin end where the default's end; with one ray a cell the rule of the finer sets for what is near is the default's."""
        coarse, NB = self.relation(), self.carrier.NB
        first = coarse.hits.view(coarse.P, NB, 16, 2)
        before = None
        for rays in (64, 256):
            fine = self.relation(rays=rays)
            hits = fine.hits.view(fine.P, NB, rays, 2)
            self.assertTrue(torch.equal(hits[:, :, :16], first))
            if before is not None:
                self.assertTrue(torch.equal(hits[:, :, :64], before))
            before = hits.clone()
            self.assertTrue(torch.equal(fine.away.view(fine.P, NB, rays)[:, :, :16], coarse.away.view(coarse.P, NB, 16)))
            # every cell sends its rays of a bin into places of their own, and each turn of the sixteen cells takes the sixteen places: the entries still fill the directions of a patch about once
            F, G = coarse.shares(coarse.P).clone().sum(1), fine.shares(fine.P).sum(1)
            self.assertLess(float((F - G).abs().mean()), .02)                                       # (measured .004 and .005)
            self.assertLess(float((F - G).abs().max()), .1)                                         # (.018 and .024)
            self.assertGreater(fine.count, coarse.count)                                            # more rays find more patches in a bin
            self.assertNotEqual(digest(fine), digest(coarse))
            self.assertTrue(torch.equal(fine.links[:fine.held, :6], coarse.links[:coarse.held, :6]))       # the links do not ask the rays

    @mock.patch.object(scene_kernel, "BODIES", 0)                                                   # (as in test_coflo_cluster_relation)
    def test_an_update_leaves_what_a_new_start_finds(self):
        for settings in (dict(segments=64, rays=64), dict(segments=256, partial=True)):
            self.put()
            rel, moved = self.relation(**settings), []
            for step in (dict(ball=shift(.4, .2, 0)), dict(ball=shift(.5, .3, 0), block=shift(.3, -.5, 0, 30)), {}):
                self.put(**step)
                moved = sorted({*moved, *step})
                kept = rel.update()
                new = self.relation(moved, **settings)
                self.assertEqual(digest(rel), digest(new), settings)
                self.assertGreater(kept["links_kept"], 0)
            del rel, new
            gc.collect()

    def test_partial_asks_the_rest_of_links_seen_in_part_alone(self):
        whole, some, coarse = self.relation(segments=256), self.relation(segments=256, partial=True), self.relation()
        self.assertEqual(some.held, coarse.held)                                                   # a link that the sixteen do not see stays unseen
        a, b = self.keyed(whole), self.keyed(some)
        rows = torch.tensor([(a[k], b[k]) for k in b], device="cuda")
        full, part = whole.segment_counts()[rows[:, 0]], some.segment_counts()[rows[:, 1]]
        self.assertTrue(torch.equal(full[:, :, 0], part[:, :, 0]))
        in_part = (part[:, 1, 0] > 0) & (part[:, 1, 0] < part[:, 0, 0])
        self.assertGreater(int(in_part.sum()), 10)
        self.assertTrue(torch.equal(full[in_part], part[in_part]))
        self.assertTrue(torch.equal(part[~in_part][:, :, -1], part[~in_part][:, :, 0]))            # the others are what their sixteen say
        c = self.keyed(coarse)                                                                     # (once: it walks every link on the host)
        self.assertEqual(set(b), set(c))                                                           # the links of the default, and no other
        self.assertTrue(torch.equal(some.links[:some.held][rows[:, 1]][~in_part][:, 6], coarse.links[:coarse.held][torch.tensor([c[k] for k in b], device="cuda")][~in_part][:, 6]))
        missed = len(a) - len(b)
        self.assertGreaterEqual(missed, 0)


if __name__ == "__main__":
    unittest.main()
