"""Links between clusters of patches and rays for what is near (coflo.transport.clusters, cluster_relation), on a closed room of meshes with a ball, a box, a cup without a lid and a sheet with two sides: what a cluster shows is
what rays past its own mesh see of it; every patch has its directions filled once, by the patches that rays find there; an update leaves what a new start at the same poses finds, to the last bit; the kernels bring to a state what
the tensors bring; and the first-hit renderer makes the same image with it as with a link for every two patches."""
import gc
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import coflo                                                            # noqa: F401  (first: sets the environment of Dr.Jit)
import mitsuba as mi

mi.set_variant("cuda_ad_rgb" if "cuda_ad_rgb" in mi.variants() else "llvm_ad_rgb")

from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical import scene_kernel                                 # noqa: E402
from coflo.physical.cuda_kernel import Kernel                           # noqa: E402
from coflo.physical.mesh_scene import MaterialGroups, MeshSceneAdapter  # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from coflo.physical.scene_kernel import KernelScene                     # noqa: E402
from coflo.rendering.first_hit import FirstHitRenderer                  # noqa: E402
from coflo.transport.cluster_relation import ClusterRelation, Pairs, middles_of  # noqa: E402
from coflo.transport.clusters import Clusters                           # noqa: E402
from coflo.transport.exposure import scene_exposure                     # noqa: E402
from coflo.transport.generator import GlobalGenerator                   # noqa: E402
from coflo.transport.link_coupling import LinkCoupling, scene_coupling  # noqa: E402
from coflo.transport.lobes import Columns, Mirror                       # noqa: E402
from coflo.transport.operator import AngularCompiler, SpatialWeights    # noqa: E402
from coflo.transport.split_states import INCIDENT, OUTGOING, SplitField, StateSplit, flat_radiance    # noqa: E402
from tests.test_coflo_scene_kernel import box, quad, sphere, write_obj   # noqa: E402
from tests.test_coflo_split_states import spread_of                     # noqa: E402

LINKS = dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1)


def shift(x, y, z, turn=0.):
    c, s, m = math.cos(math.radians(turn)), math.sin(math.radians(turn)), np.eye(4)
    m[:2, :2], m[:3, 3] = [[c, -s], [s, c]], (x, y, z)
    return m


def room(folder, lit=False, board=None):
    """(adapter, carrier): 6 x 4 x 3, the walls towards the inside. Small patches on the things, so that they are clusters for the walls. board: a skirting board on the wall at the back, 0.3 high and 0.08 thick, a closed mesh
    whose back lies in the wall; "turned": with the corners of its triangles the other way round."""
    folder, wall = Path(folder), dict(type="diffuse", reflectance=dict(type="rgb", value=[.6, .5, .4]))
    cup = [quad(*x, 3, 3) for x in (((0, 0, 0), (.6, 0, 0), (0, .6, 0)), ((0, 0, .7), (.6, 0, 0), (0, 0, -.7)), ((.6, .6, .7), (-.6, 0, 0), (0, 0, -.7)), ((0, .6, .7), (0, -.6, 0), (0, 0, -.7)), ((.6, 0, .7), (0, .6, 0), (0, 0, -.7)))]
    first = np.cumsum([0] + [len(q[0]) for q in cup])
    cup = np.concatenate([q[0] for q in cup]) + np.array([1., -1.4, .3]), np.concatenate([q[1] + k for q, k in zip(cup, first)]), None, None        # (its inside alone: from behind nobody sees it)
    meshes = dict(floor=quad((-3, -2, 0), (6, 0, 0), (0, 4, 0)), ceiling=quad((-3, -2, 3), (0, 4, 0), (6, 0, 0)), front=quad((-3, -2, 0), (0, 0, 3), (6, 0, 0)), back=quad((-3, 2, 0), (6, 0, 0), (0, 0, 3)),
                  left=quad((-3, -2, 0), (0, 4, 0), (0, 0, 3)), right=quad((3, -2, 0), (0, 0, 3), (0, 4, 0)), ball=sphere(.45, (-1.3, .3, .9), 10, 16), block=box((.3, .3, .3), (.2, .6, .305)), cup=cup,
                  sheet=quad((-2.4, -1.2, 1.2), (.8, .1, 0), (0, .3, .8)))
    if board:
        V, F, N, T = box((2.9, .04, .15), (0, 1.9601, .15))
        meshes["board"] = V, F[:, ::-1] if board == "turned" else F, N, T
    for name, (V, F, N, T) in meshes.items():
        write_obj(folder / f"{name}.obj", V, F, N, T)
    glossy = dict(type="roughplastic", distribution="beckmann", alpha=.3, nonlinear=False, diffuse_reflectance=dict(type="rgb", value=[.3, .4, .5]))
    parts = {name: dict(type="obj", id=name, filename=str(folder / f"{name}.obj"), face_normals=meshes[name][2] is None, bsdf=dict(glossy) if name in ("ball", "cup") else dict(type="twosided", bsdf=dict(wall)) if name == "sheet" else dict(wall))
             for name in meshes}
    if lit:
        write_obj(folder / "lamp.obj", *quad((-.4, -.4, 2.9), (0, .8, 0), (.8, 0, 0)))
        parts["lamp"] = dict(type="obj", id="lamp", filename=str(folder / "lamp.obj"), face_normals=True, bsdf=dict(wall), emitter=dict(type="area", radiance=dict(type="rgb", value=[9., 8., 7.])))
    scene = mi.load_dict(dict(type="scene", integrator=dict(type="direct"), sensor=dict(type="perspective", fov=70, to_world=mi.ScalarTransform4f.look_at(origin=[2.6, -1.8, 2.], target=[-.6, .3, .8], up=[0, 0, 1]),
                              film=dict(type="hdrfilm", width=48, height=32, rfilter=dict(type="box")), sampler=dict(type="independent")), **parts))
    adapter = MeshSceneAdapter(scene, .55, sizes=dict(ball=.2, block=.2, cup=.2, sheet=.3), mesh=dict(partition="atlas"))
    return adapter, SurfaceCarrier(adapter.specs, device="cuda")


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class ClusterRelationTest(unittest.TestCase):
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
        """A relation of a new kernel scene, for which the shapes ``loose`` are moving ones from the start."""
        scene = KernelScene(self.adapter, self.carrier, loose=loose)
        return ClusterRelation(scene, self.carrier, exposure=scene_exposure(self.adapter, self.carrier), **settings)

    def same(self, a, b):
        """Two relations hold the same entries, to the last bit, and the same links, in whatever order."""
        self.assertEqual((a.count, a.held), (b.count, b.held))
        self.assertTrue(torch.equal(a.data[:a.count], b.data[:b.count]) and torch.equal(a.fans[:a.count], b.fans[:b.count]))
        links = [r.links[:r.held][torch.argsort(r.links[:r.held, 0].long() * r.clusters.N + r.links[:r.held, 1].long())][:, :7] for r in (a, b)]
        self.assertTrue(torch.equal(*links))
        self.assertTrue(torch.equal(a.clear, b.clear))
        self.assertTrue(torch.equal(a.used, b.used))
        self.assertTrue(torch.equal(a.laid[a.used[0, :a.P]], b.laid[b.used[0, :b.P]]))
        self.assertTrue(a.bare is None and b.bare is None or torch.equal(a.bare, b.bare))

    def test_the_trees_hold_every_patch_and_their_balls_hold_the_patches(self):
        C, T = Clusters(self.carrier), None
        T, P = C.tree, C.P
        for root in T.roots:
            members = T.patch[T.begin[root]:T.begin[root] + T.size[root]]
            np.testing.assert_array_equal(np.sort(members), np.flatnonzero(C.surface_of_patch == C.surface[root]))
        inner = np.arange(P, C.N)
        parts = T.child[inner]
        np.testing.assert_array_equal(T.size[parts].sum(1), T.size[inner])
        x = C.rest["cell"][:, :, :3].cpu().numpy()
        for k in range(C.N):
            of = T.patch[T.begin[k]:T.begin[k] + T.size[k]]
            self.assertLess(np.linalg.norm(x[of] - T.ball[k, :3], axis=2).max(), T.ball[k, 3] * (1 + 1e-9))
        again = Clusters(self.carrier)
        for name in ("seen", "cells", "shows", "bins"):
            self.assertTrue(torch.equal(getattr(C, name), getattr(again, name)))

    def test_a_cluster_shows_what_its_own_mesh_leaves_free(self):
        """The table against rays through a scene, for the clusters of the cup and of the ball: a cell is seen where the way out of the cluster's ball is free of everything that belongs to the same mesh."""
        car, C = self.carrier, Clusters(self.carrier).follow()
        scene, T, way = KernelScene(self.adapter, car), C.tree, middles_of(C.T, "cuda").float()
        cells, some = C.by_rows(C.cells), 0
        for name in ("cup", "ball"):
            root = int(T.roots[C.surface[T.roots] == car.index[name]][0])
            for node in (root, int(T.child[root, 0])):
                rows = torch.arange(T.begin[node], T.begin[node] + T.size[node], device="cuda")
                p, ball = C.patch_of_row[rows], C.ball[node]
                x = C.cell[p][:, None].expand(-1, len(way), -1, -1)                                 # [patches, texels, cells, 9]
                d = way[None, :, None].expand(len(p), -1, 16, -1)
                faces = (x[..., 3:6] * d).sum(3)
                y = x[..., :3] - ball[:3]
                along = (y * d).sum(3)
                leave = -along + (along ** 2 - (y ** 2).sum(3) + ball[3] ** 2).sqrt()
                met = scene.meets((x[..., :3] + 1e-4 * d).reshape(-1, 3).contiguous(), d.reshape(-1, 3).contiguous())
                first = met[1][:, 0].view(faces.shape)
                own = (met[0][:, 4].view(faces.shape) == car.index[name])
                sees = (faces > 1e-6) & ~(own & (first < leave - 1e-4))
                other = ~own & (first < leave) & (met[0][:, 4].view(faces.shape) >= 0)               # (another thing within the ball: the ray does not tell what lies behind)
                table = ((cells[rows][:, :, None].int() >> torch.arange(16, device="cuda")) & 1).bool()
                self.assertLess(float(((table != sees) & ~other & (faces.abs() > 1e-4)).float().mean()), 1e-3)
                some += int((~sees & (faces > 1e-3)).sum())
        self.assertGreater(some, 1000)                                                              # (cells that face somebody and are hidden)
        # a ball shows its silhouette in every direction
        root = int(T.roots[C.surface[T.roots] == car.index["ball"]][0])
        torch.testing.assert_close(C.shows[root], torch.full_like(C.shows[root], math.pi * .45 ** 2), rtol=.09, atol=0)

    def test_every_direction_of_a_patch_is_filled_once(self):
        """The room is closed: the shares of a patch's directions that the others fill sum to one, with what it sees of itself and of the back of the cup; and they are the shares that many rays find."""
        car, rel = self.carrier, self.relation()
        P, F = car.NP, rel.shares(car.NP)
        self.assertGreater(int((rel.links[:rel.held, 1] >= P).sum()), 200)                          # links that leave clusters ..
        self.assertLess(int(rel.links[:rel.held, 0].max()), P)                                      # .. and all arrive at patches
        np.testing.assert_array_equal(rel.clusters.tree.begin[:P], np.arange(P))                    # (which have the first rows of the tables, each its own: the kernels read them so)
        np.testing.assert_array_equal(rel.clusters.tree.patch[:P], np.arange(P))
        n, times, scene = 4096, 16, rel.scene
        g = torch.Generator(device="cuda").manual_seed(4)
        want, lost = torch.zeros((P, P), device="cuda"), torch.zeros(P, device="cuda")
        cdf = torch.cumsum(car.bin_projected, 0) / car.bin_projected.sum()
        for p in torch.arange(P, device="cuda").repeat(times).split(512):
            q = torch.rand((len(p) * n, 4), generator=g, device="cuda", dtype=torch.float64)
            bins = torch.searchsorted(cdf, torch.rand(len(q), generator=g, device="cuda", dtype=torch.float64)).clamp_max(car.NB - 1)
            of = p.repeat_interleave(n)
            x, _, w = car.rays(of, bins, q)
            s, _, _, cosine, _ = scene.addressed((x + 1e-4 * w).float().contiguous(), w.float().contiguous())
            ok = (s >= 0) & (cosine > 1e-6)
            want.index_put_((of[ok], s[ok]), torch.full((int(ok.sum()),), 1 / (n * times), device="cuda"), accumulate=True)
            lost.index_add_(0, of[~ok], torch.full((int((~ok).sum()),), 1 / (n * times), device="cuda"))
        whole, total = rel._open == 0xffff, F.sum(1) + want.diagonal() + lost                       # (the floor under the block and the block's own underside take nothing)
        self.assertGreater(int(whole.sum()), .9 * P)
        self.assertLess(abs(float(total[whole].mean()) - 1), .01)                                   # (measured 1.0043)
        self.assertLess(float((total[whole] - 1).abs().max()), .15)
        surface = car.patch_surface
        for k in range(len(car.specs)):                                                             # what each surface takes from each other one
            by = lambda M: torch.zeros(len(car.specs), device="cuda").index_add_(0, surface, M[whole & (surface == k)].mean(0))
            self.assertLess(float((by(F) - by(want.fill_diagonal_(0))).abs().max()), .02)
        apart = (F - want).abs().sum(1)[whole]                                                      # (the sum over some hundred patches, the noise of the rays with it)
        self.assertLess(float(apart.mean()), .15)

    @mock.patch.object(scene_kernel, "BODIES", 0)                                                   # (what is kept of a body that moves was found at another pose: equal, but not to the last bit)
    def test_an_update_leaves_what_a_new_start_finds(self):
        rel = self.relation()
        self.assertEqual(rel.stats["links_made"], 0)
        poses = [dict(ball=shift(.4, .2, 0)), dict(ball=shift(.5, .3, 0), block=shift(.3, -.5, 0, 30)), dict(ball=shift(1., .3, .2), block=shift(.3, -.5, 0, 30)), dict(ball=shift(-.3, 0, .1), block=shift(.1, 0, 0, 80)), {}]
        moved = []
        for k, step in enumerate(poses):
            self.put(**step)
            moved = sorted({*moved, *step})
            kept = rel.update()
            self.same(rel, self.relation(moved))
            self.assertGreater(kept["links_kept"], 0)
            if k > 1:                                                                               # (a shape that had not moved before leaves what stands)
                self.assertLess(kept["links_asked"], .8 * kept["links"])
        version = rel.version
        rel.update()                                                                                # nothing has moved
        self.assertEqual(rel.version, version)

    def test_a_surface_that_is_never_looked_at_receives_by_fewer_links(self):
        """ClusterRelation(unseen=): where such a surface receives fewer links stand for more, and its patches still see as much of the others; all other surfaces have the links and entries that they had. An update leaves what a
        new start finds."""
        car = self.carrier
        unseen = torch.zeros(len(car.specs), dtype=torch.bool, device="cuda")
        unseen[car.index["ball"]] = True
        self.put(ball=shift(.4, .2, 0))
        plain, some = self.relation(["ball"]), self.relation(["ball"], unseen=unseen)
        to_ball = lambda r: (unseen[car.patch_surface[r.links[:r.held, 0].long()]], unseen[car.patch_surface[torch.div(r.data[:r.count, 0].long(), car.NB, rounding_mode="floor")]])
        (a, b), (c, d) = to_ball(plain), to_ball(some)
        self.assertLess(int(c.sum()), .6 * int(a.sum()))
        self.assertLessEqual(int(d.sum()), int(b.sum()))                                            # (what a link stands for the rays need not tell)
        self.assertEqual((int((~a).sum()), int((~b).sum())), (int((~c).sum()), int((~d).sum())))
        F, G = (r.shares(car.NP).double() for r in (plain, some))
        ball = unseen[car.patch_surface[:car.NP]]
        torch.testing.assert_close(G[~ball], F[~ball], rtol=0, atol=1e-6)
        self.assertLess(float((G[ball].sum(1) - F[ball].sum(1)).abs().mean()), .02)
        by_surface = lambda X: torch.zeros((car.NP, len(car.specs)), dtype=torch.float64, device="cuda").index_add_(1, car.patch_surface[:car.NP], X)[ball]
        self.assertLess(float((by_surface(G) - by_surface(F)).abs().sum(1).mean()), .05)
        self.put(ball=shift(.5, .3, .1))
        some.update()
        self.same(some, self.relation(["ball"], unseen=unseen))

    def test_what_moves_as_one_body_keeps_its_relation(self):
        """The room goes and turns as a whole, past the ball that stands, and then the ball does too: only what they have to do with each other is asked again, and it is what a new start finds."""
        rel, others = self.relation(), [s.shape_id for s in self.carrier.specs if s.shape_id != "ball"]
        stood = rel.stats["links_kept"]
        for k, motion in enumerate((shift(.2, .1, .05, 8), shift(.35, -.1, .1, -15), shift(-.2, .1, -.05, 24))):
            self.put(**{name: motion for name in others}, **({"ball": shift(.1, .1, 0)} if k == 2 else {}))
            told = rel.update()
            self.assertEqual(sorted(len(body) for body in rel.scene.bodies), [len(others)] if k < 2 else [1, len(others)])
            self.assertGreater(told["links_kept"], .5 * stood)
            self.assertLess(told["links_asked"], .5 * told["links"])
            new = self.relation()
            self.assertLess(abs(rel.held - new.held), .002 * new.held)
            self.assertLess(abs(rel.count - new.count), .002 * new.count)
            F, want = rel.shares(rel.P), new.shares(rel.P)                                          # (what stands in the way was found at another pose: a segment that grazes something may count the other way)
            self.assertLess(float((F - want).abs().sum(1).mean()), .003)
            self.assertLess(float((F.sum(1) - want.sum(1)).abs().max()), .05)

    def test_links_from_behind_the_own_body_are_not_made(self):
        """A shell of many patches, the ball, goes about in the room: links that would arrive on its patches through the ball itself are left out, and what is left lets the same light pass."""
        from coflo.transport import cluster_relation as module
        self.put(ball=shift(.4, .2, 0))
        rel = self.relation(["ball"])
        begin = module.ClusterRelation._begin

        def blind(self):                                                                            # as if every patch saw out everywhere
            begin(self)
            self._free.fill_(-1)
        with mock.patch.object(module.ClusterRelation, "_begin", blind):
            whole = self.relation(["ball"])
        ball = self.carrier.index["ball"]
        arrive = lambda r: int((r.clusters._node_surface[r.links[:r.held, 0].long()] == ball).sum())
        print("links onto the ball:", arrive(rel), "of", arrive(whole))
        self.assertLess(arrive(rel), arrive(whole))
        F, G = rel.shares(rel.P), whole.shares(rel.P)
        self.assertLess(float((F - G).abs().max()), 2e-6)

    @mock.patch.object(scene_kernel, "BODIES", 0)
    def test_an_update_that_needs_more_room_than_there_is_makes_it(self):
        from coflo.transport import cluster_relation as module
        self.put(ball=shift(.4, .2, 0))
        want = self.relation(["ball"])
        with mock.patch.object(module, "MOVED", 512):                                               # (fewer than the first update finds)
            rel = self.relation(["ball"])
            self.same(rel, want)
            rel._told = [k // 9 for k in rel._told]                                                 # as if the last update had found next to nothing
            self.put(ball=shift(.9, .1, -.1))
            rel.update()
        self.same(rel, self.relation(["ball"]))

    def test_which_shapes_count_as_moving_ones_changes_nothing(self):
        """What stands is asked once for the shapes that stand and at every update for the others: together they stop the segments that a single question to all of them finds stopped."""
        self.put(ball=shift(.9, .1, -.1))
        a, b = self.relation(["ball"]), self.relation(["ball", "block", "cup", "sheet"])
        self.assertGreater(a.stood, b.stood)
        F, G = (r.shares(self.carrier.NP) for r in (a, b))
        torch.testing.assert_close(F, G, rtol=0, atol=2e-6)
        self.assertTrue(torch.equal(a.data[:a.count], b.data[:b.count]))

    def old_table(self, rel):
        """F [P, P] by the kernels that fill the table, on zeros: what shares() of a relation gave before it knew pairs without a table."""
        run, C, (list_, tally, open_), P = rel.program, rel._given[1], rel._reviewed, rel.P
        F = torch.zeros((P, P), dtype=torch.float32, device="cuda")
        run.far_factors(rel.stood, C, rel._stood_links, F)
        run.near_factors(rel.wide, rel.data, rel.NB, P, rel._projected, F)
        run.far_changes(open_, C, rel.links, list_, tally, F)
        run.far_factors(rel.wide_links - rel.stood, C, rel.links[rel.stood:], F)
        return F

    def test_the_pairs_without_their_table_give_its_products_and_sums(self):
        """ClusterRelation(pairs="sparse"): shares() holds the places of the table that something fills and never the table. The table made from them, F @ x and F.sum(1) are those of the dense one but for the order in which
        numbers are added, at rest and through edits; what the links between standing things bring is kept through an edit, by the same tensors; the relation itself is the same to the last bit. The default is the table,
        made as before and by none of the new kernels."""
        P, g = self.carrier.NP, torch.Generator(device="cuda").manual_seed(5)
        x, z = torch.randn((P, 128), generator=g, device="cuda"), torch.randn((P, 5), generator=g, device="cuda")
        dense, sparse = self.relation(["ball", "block"]), self.relation(["ball", "block"], pairs="sparse")
        self.assertEqual((dense.pairs, ClusterRelation.__init__.__defaults__[-1]), ("dense", "dense"))
        asked, launch, kept = [], Kernel.__call__, None

        def watched(kernel, *args):
            asked.append(kernel.name)
            return launch(kernel, *args)
        for k, step in enumerate(({}, dict(ball=shift(.4, .2, 0)), dict(ball=shift(.5, .3, 0), block=shift(.3, -.5, 0, 30)), dict(ball=shift(1., .3, .2), block=shift(.3, -.5, 0, 30)), {})):
            self.put(**step)
            dense.update(), sparse.update()
            self.same(dense, sparse)
            with mock.patch.object(Kernel, "__call__", watched):
                F = dense.shares(P)
            self.assertEqual(set(asked), {"far_factors", "near_factors", "far_changes"})
            asked.clear()
            self.assertIs(F, dense._F)
            self.assertIsNone(dense._sparse)
            torch.testing.assert_close(F, self.old_table(dense), rtol=0, atol=2e-6)
            S = sparse.shares(P)
            self.assertIsInstance(S, Pairs)
            self.assertIs(S, sparse.shares(P))
            self.assertTrue(sparse._F is None and sparse._far is None)
            self.assertTrue(sparse.settle())
            filled = int((F != 0).sum())
            self.assertGreater(filled, .1 * P * P)
            self.assertGreaterEqual(S.places, filled)                                               # (a pair can have an entry in two direction bins)
            self.assertLess(S.nbytes(), 6 * 1.3 * S.places + 64 * P + 64000)                        # six bytes a place, room for an eighth more twice over, and the rows
            torch.testing.assert_close(S.dense(), F, rtol=0, atol=2e-6)
            torch.testing.assert_close(S @ x, F @ x, rtol=0, atol=2e-5)
            torch.testing.assert_close(S @ z, F @ z, rtol=0, atol=2e-5)                           # (five columns: the kernel of one number a lane)
            torch.testing.assert_close(S.sum(1), F.sum(1), rtol=0, atol=2e-5)
            self.assertIs(S.to("cuda"), S)
            if k == 0:
                kept = S.val0, S.val0.clone(), S.col0.clone(), S.begin0.clone(), S.begin1.clone()
            else:                                                                                   # what stands: the same tensors with the same numbers; what moved is made anew
                self.assertIs(S.val0, kept[0])
                self.assertTrue(torch.equal(S.val0, kept[1]) and torch.equal(S.col0, kept[2]) and torch.equal(S.begin0, kept[3]))
                if step:
                    self.assertFalse(torch.equal(S.begin1, kept[4]))
        self.assertGreater(S.stood, 0)
        with self.assertRaises(RuntimeError), torch.enable_grad():
            S @ x.clone().requires_grad_(True)
        with self.assertRaises(ValueError):
            self.relation(pairs="half")

    def test_pairs_that_had_too_little_room_are_asked_for_again(self):
        """After an update that does not wait for the device the places of shares() have the room of the last ones and an eighth: settle() says when that was too little, counts the relation as another one, and the next
        shares() has room."""
        P = self.carrier.NP
        self.put(ball=shift(.4, .2, 0))
        rel, dense = self.relation(["ball"], pairs="sparse"), self.relation(["ball"])
        S = rel.shares(P)
        self.assertTrue(rel.settle())
        room, places = len(S.col1), S.places - S.stood
        self.assertGreater(places, 8192)
        self.put(ball=shift(.9, .1, -.1))
        rel.update(wait=False), dense.update()
        S.total, S.col1, S.val1 = 0, None, None                                                     # as if the last update had found next to nothing
        version = rel.version
        self.assertIs(rel.shares(P), S)
        self.assertLess(len(S.col1), min(room, places))
        self.assertFalse(rel.settle())
        self.assertFalse(rel.settle())                                                              # (until they are asked for again)
        self.assertEqual(rel.version, version + 1)
        rel.shares(P)
        self.assertTrue(rel.settle())
        self.assertEqual(rel.version, version + 1)
        rel.update()
        self.same(rel, dense)
        F = dense.shares(P)                                                                         # (the table of a relation that went through the same edit: that of a new start differs from it in two places by 3e-4, dense as well)
        torch.testing.assert_close(rel.shares(P).dense(), F, rtol=0, atol=2e-6)
        torch.testing.assert_close(rel.shares(P).sum(1), F.sum(1), rtol=0, atol=2e-5)

    def test_the_renderer_makes_the_same_state_with_pairs_without_their_table(self):
        """FirstHitRenderer(clusters=dict(pairs="sparse")) with a generator: the relation never holds a table, and the state is that of the default but for the rounding of the tokens (the products with the table go
        through the tensor cores, whose factors have ten bits), at rest and as things move."""
        with tempfile.TemporaryDirectory() as folder:
            adapter, car = room(folder, lit=True)
            groups, operators = MaterialGroups(adapter, car), {}
            for g, points in groups.representatives(per_group=1, seed=1).items():
                patch, q, scale = points[0]
                operators[g] = AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(adapter, car, patch, q, scale, seed=17)], 64, seed=5 + g)
            spatial = SpatialWeights(car, 7, 5, groups.group_scale, per_node=64, seed=2, stratified=True)
            torch.manual_seed(3)
            net, local = GlobalGenerator().to("cuda").eval(), (torch.rand((car.NP, 16), device="cuda"), ((0., 0., 1.5), 3.))
            made = [FirstHitRenderer(adapter, car, operators, spatial, net, local, links=LINKS, factors=1e-9, reconstructor=None, **way) for way in ({}, dict(clusters=dict(pairs="sparse")))]
            self.assertEqual([r.coupling.rel.pairs for r in made], ["dense", "sparse"])
            for step in ({}, dict(ball=shift(.8, -.4, .3)), dict(ball=shift(1., -.4, .3), block=shift(0, -.6, 0, 40)), dict(ball=shift(1.1, -.4, .3), block=shift(0, -.6, 0, 40))):
                adapter.place(car, dict({s.shape_id: np.eye(4) for s in car.specs}, **step))
                for r in made:
                    r.update()
                a, b = (r.state.values.double() for r in made)
                self.assertLess(float((a - b).norm() / a.norm()), 5e-3)
                geometry = [r.coupling.patch_geometry(*r.local) for r in made]
                self.assertIsInstance(geometry[0].F, torch.Tensor)
                self.assertIsInstance(geometry[1].F, Pairs)
                torch.testing.assert_close(geometry[1].x, geometry[0].x, rtol=0, atol=2e-5)          # (its last column is the open share, from the sums of the rows)
                rel = made[1].coupling.rel
                self.assertTrue(rel._F is None and rel._far is None)
                light = [r.image(16, 3)[1]["H"].sum(1).double() for r in made]
                self.assertLess(float((light[0] - light[1]).norm() / light[0].norm()), 5e-3)
            made = r = rel = geometry = None
            gc.collect()

    def split_of(self, lobed):
        """Split states with the ball by the columns of a lobe and as a mirror on some of its patches, the cup as a mirror; or without a direction anywhere."""
        car = self.carrier
        on = lambda name: car.patch_surface == car.index[name]
        flat, parts = torch.ones(car.NP, dtype=torch.bool, device="cuda"), []
        if lobed:
            groups = MaterialGroups(self.adapter, car)
            patch, q, scale = next(v for g, v in groups.representatives(per_group=1, seed=1).items() if "roughplastic" in groups.info[g]["bsdf"].lower())[0]
            from coflo.transport.operator import RotationOperator
            K = RotationOperator(AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(self.adapter, car, patch, q, scale, seed=17)], 64, seed=5), car.nz, car.nphi)
            ball, cup = (torch.nonzero(on(name))[:, 0] for name in ("ball", "cup"))
            flat[ball] = flat[cup] = False
            parts = [(Columns(K, .01), ball), (Mirror(K, 0.), torch.cat((ball[::3], cup))), (Columns.uniform(car.nz, car.nphi, 11, 7), cup[::2])]
        return StateSplit(car, flat, parts)

    def close(self, state, dense, rtol):
        flat, full, held = spread_of(state.split, dense)
        for a, b in ((state.flat, flat), *zip(state.held, held)):
            torch.testing.assert_close(a, b, rtol=0, atol=rtol * float(b.abs().max()))

    def test_the_kernels_bring_what_the_tensors_bring(self):
        """C on split states against the tensor path on dense ones; the block stands on the floor and covers a part of it."""
        car = self.carrier
        self.put(ball=shift(.4, .2, 0))
        rel = self.relation(["ball"])
        self.assertGreater(len(rel.exposure.partial), 0)
        C = LinkCoupling(rel, exposure=rel.exposure)
        for lobed in (False, True):
            split = self.split_of(lobed)
            out = SplitField(split, *OUTGOING)
            out.values[:] = torch.rand(out.values.shape, generator=torch.Generator(device="cuda").manual_seed(11), device="cuda") ** 3
            want = C.apply(out.dense())
            self.close(C.apply(out), want, 1e-4)
            unread = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
            unread[split.flat_patches[::3]] = True
            unread[split.lobed_patches[::2]] = True
            given = SplitField(split, *INCIDENT)
            given.values.fill_(.5)
            given.unlit = torch.ones(car.NP, dtype=torch.bool, device="cuda")                      # (.. as a source's state, that nothing reached: true no more)
            C.apply(out, given, unread=unread, over=True)
            self.assertIsNone(given.unlit)
            want.values.view(car.NP, -1, 3)[unread] = 0
            self.close(given, want, 1e-4)
            dark = out.dense()
            quiet = split.flat_patches[1::2]
            dark.values.view(car.NP, -1)[quiet] = 0
            out.unlit = torch.zeros(car.NP, dtype=torch.bool, device="cuda")                       # patches of which the state says that they send nothing
            out.unlit[quiet] = True
            self.close(C.apply(out), C.apply(dark), 1e-4)
            out.unlit = None
            # looked at: the light lies on the cells that see it; on lobed patches the light of all directions together
            want = C.apply(out.dense(), seen=True).values.view(car.NP, car.NB, 49, 49, 3).sum((1, 3))
            got = C.apply(out, seen=True)
            near = lambda a, b: torch.testing.assert_close(a, b, rtol=0, atol=1e-4 * float(b.max()))
            # .. and it is as much as if it lay evenly, on every patch: an entry counts the cells that see its sender by their size
            near(want.sum(1), C.apply(out.dense()).values.view(car.NP, -1, 3).sum(1))
            near(got.flat, want[split.flat_patches])
            for part, z in zip(split.parts, got.held):
                if isinstance(part.op, Mirror) or part.op.numbers == 1:
                    near(z.sum(1), want[part.patches])


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class ThingsOnSurfacesTest(unittest.TestCase):
    """A thing that stands on a surface, or hangs on it, as a closed mesh without a gap."""

    def test_what_a_closed_mesh_stands_on_is_covered(self):
        for board in ("plain", "turned"):
            with tempfile.TemporaryDirectory() as folder:
                adapter, car = room(folder, board=board)
                scene = KernelScene(adapter, car)
                under = lambda ex, name: float(((1 - ex.exposed) * car.patch_area)[car.patch_surface == car.index[name]].sum())
                ex, before = (scene_exposure(adapter, car, scene=s) for s in (scene, None))
                # the wall behind the board; without the scene for kernels its front is too far away to be found. (With its triangles the other way round a strip over the floor is missed, where rays meet the floor and the board's
                # base at the same place)
                self.assertAlmostEqual(under(ex, "back"), 5.8 * .3, delta=.02 if board == "plain" else .3)
                self.assertLess(under(before, "back"), .1)
                self.assertAlmostEqual(under(ex, "floor"), .6 * .6 + 5.8 * .08, delta=.03)      # the block's base and the board's; the ball, the cup and the sheet hang in the air
                for name in ("ceiling", "left", "right", "front"):
                    self.assertLess(under(ex, name), .03, name)
                adapter = car = scene = ex = before = None
                gc.collect()

    def test_a_room_covers_nothing_that_stands_in_it(self):
        """A room as one closed mesh, and in it a block with its back 6 cm before a wall, nearer than twice the size of its patches: the wall is met from within in all directions there, but the block stands in the room. What a second
        block stands on without a gap is covered as ever."""
        with tempfile.TemporaryDirectory() as folder:
            meshes = dict(room=box((2, 1.5, 1), (0, 0, 1)), block=box((.5, .4, .3), (0, 1.04, .8)), low=box((.3, .3, .2), (-1, -.6, .2)))
            meshes["room"] = meshes["room"][0], meshes["room"][1][:, ::-1], None, None                  # (towards the inside)
            for name, mesh in meshes.items():
                write_obj(Path(folder) / f"{name}.obj", *mesh)
            grey = dict(type="diffuse", reflectance=dict(type="rgb", value=.5))
            scene = mi.load_dict(dict(type="scene", sensor=dict(type="perspective"), **{name: dict(type="obj", id=name, filename=str(Path(folder) / f"{name}.obj"), face_normals=True, bsdf=grey) for name in meshes}))
        adapter = MeshSceneAdapter(scene, .4, mesh=dict(partition="atlas"))
        car = SurfaceCarrier(adapter.specs, device="cuda")
        ex = scene_exposure(adapter, car, scene=KernelScene(adapter, car))
        under = {name: float(((1 - ex.exposed) * car.patch_area)[car.patch_surface == car.index[name]].sum()) for name in ("room", "block", "low")}
        self.assertLess(under["block"], 1e-6)                                   # (its back alone has .6 m^2)
        self.assertAlmostEqual(under["room"], .36, delta=.02)                   # the floor under the low block

    def test_the_foot_of_a_thing_in_a_slab_is_covered_and_the_rest_gets_its_light(self):
        """A pillar whose foot reaches 4 cm into the slab of a floor 12 m wide: along its normals the way out of the slab is long. The strip in the slab is covered, and what is left of these patches gets all the light that comes from
        around it: of the directions of a patch as much is filled, for its bare part, as of a pillar that stands on the slab. A slab with a side missing covers nothing that way."""
        depth, filled = .04, {}
        for name, z, open_ in (("sunk", -depth, False), ("on", 0., False), ("open", -depth, True)):
            with tempfile.TemporaryDirectory() as folder:
                V, F, N, T = box((6., 6., .03), (0, 0, -.03))
                meshes = dict(slab=(V, F[2:] if open_ else F, None, None), roof=box((6., 6., .05), (0, 0, 3.05)), pillar=box((.4, .2, 1.), (0, 0, 1. + z)))
                for k, mesh in meshes.items():
                    write_obj(Path(folder) / f"{k}.obj", *mesh)
                grey = dict(type="diffuse", reflectance=dict(type="rgb", value=.5))
                scene = mi.load_dict(dict(type="scene", sensor=dict(type="perspective"), **{k: dict(type="obj", id=k, filename=str(Path(folder) / f"{k}.obj"), face_normals=True, bsdf=grey) for k in meshes}))
            adapter = MeshSceneAdapter(scene, 1., sizes=dict(pillar=.2), mesh=dict(partition="atlas"))
            car = SurfaceCarrier(adapter.specs, device="cuda")
            kernels = KernelScene(adapter, car)
            self.assertEqual(kernels.closed.tolist(), [k != "slab" or not open_ for k in kernels.shape_ids])
            ex = scene_exposure(adapter, car, scene=kernels)
            under = float(((1 - ex.exposed) * car.patch_area)[car.patch_surface == car.index["pillar"]].sum())
            on_floor = .8 * .4                                                  # (its base lies in the slab, or on it)
            if open_:
                continue
            self.assertAlmostEqual(under, on_floor + (2.4 * depth if name == "sunk" else 0.), delta=.01, msg=name)
            split = StateSplit(car, torch.ones(car.NP, dtype=torch.bool, device="cuda"), [])
            out, S = SplitField(split, *OUTGOING), 7
            flux = 1 / flat_radiance(car, split.flat_patches, out.nodes[0])
            flux[ex.partial] *= ex.pushed(S, out.nodes[0])
            flux[ex.hidden] = 0
            out.flat[:] = flux[:, :, None].float()                              # (every surface sends the same)
            got = LinkCoupling(ClusterRelation(kernels, car, exposure=ex), exposure=ex).apply(out).flat[:, :, 0].sum(1)
            c = car.rays(torch.arange(car.NP, device="cuda"), torch.zeros(car.NP, dtype=torch.long, device="cuda"), torch.full((car.NP, 4), .5, dtype=torch.float64, device="cuda"))[0]
            foot = (car.patch_surface == car.index["pillar"]) & (c[:, 2] < .15) & (c[:, 2] > -.035) & (ex.exposed > .3)
            self.assertGreater(int(foot.sum()), 8)
            foot = foot[split.flat_patches]
            filled[name] = float((got / (math.pi * car.patch_area * ex.exposed)[split.flat_patches])[foot].mean())
        self.assertAlmostEqual(filled["sunk"] / filled["on"], 1., delta=.03)    # (1.005; it was .75)

    def test_the_light_lies_where_nothing_near_shades_it(self):
        """Every surface but the things on the floor and on the wall sends the same light: how much of it comes to the places of a patch is the share of their directions in which something bright is met first. What comes from far
        away used to lie on all of a patch, on its covered part and in the shade of a thing too."""
        with tempfile.TemporaryDirectory() as folder:
            adapter, car = room(folder, board="plain")
            scene = KernelScene(adapter, car)
            rel = ClusterRelation(scene, car, exposure=scene_exposure(adapter, car, scene=scene))
            split, on, S, G, K = StateSplit(car, torch.ones(car.NP, dtype=torch.bool, device="cuda"), []), lambda *names: torch.isin(car.patch_surface, torch.tensor([car.index[n] for n in names], device="cuda")), 7, 12, 400
            out, C, ex = SplitField(split, *OUTGOING), LinkCoupling(rel, exposure=rel.exposure), rel.exposure
            flux = 1 / flat_radiance(car, split.flat_patches, out.nodes[0])
            flux[ex.partial] *= ex.pushed(S, out.nodes[0])
            flux[ex.hidden] = 0
            bright = ~on("block", "board", "cup")
            out.flat[:] = (flux * bright[split.flat_patches, None])[:, :, None].float()
            got = C.apply(out, seen=True).flat[:, :, 0]
            # the same by rays, from the middles of G x G parts of the patches of the floor and of the wall with the board
            some = torch.nonzero(on("floor", "back"))[:, 0]
            c = (torch.arange(G, device="cuda", dtype=torch.float64) + .5) / G
            q = torch.stack((c.repeat_interleave(G), c.repeat(G), *torch.full((2, G * G), .5, device="cuda", dtype=torch.float64)), 1)
            x, n, _ = car.rays(some.repeat_interleave(G * G), torch.zeros(len(some) * G * G, dtype=torch.long, device="cuda"), q.repeat(len(some), 1))
            u = (torch.arange(K, device="cuda") + .5) / K
            local = torch.stack((u.sqrt() * torch.cos(2.399963 * torch.arange(K, device="cuda")), u.sqrt() * torch.sin(2.399963 * torch.arange(K, device="cuda")), (1 - u).sqrt()), 1).double()
            side = torch.nn.functional.normalize(torch.linalg.cross(n, torch.tensor([[.3, .5, .8]], dtype=torch.float64, device="cuda").expand_as(n)), dim=1)
            d = torch.einsum("kc,ncx->nkx", local, torch.stack((side, torch.linalg.cross(n, side), n), 1))
            which, _ = scene.meets((x + 1e-4 * n)[:, None].expand_as(d).reshape(-1, 3).float().contiguous(), d.reshape(-1, 3).float().contiguous())
            lit = (which[:, 4] >= 0) & torch.isin(which[:, 4], torch.tensor([car.index[k] for k in ("floor", "ceiling", "front", "back", "left", "right", "ball", "sheet")], device="cuda"))
            E = lit.view(len(x), K).double().mean(1).view(len(some), G * G)
            hat = lambda size: (1 - (c[None] * (size - 1) - torch.arange(size, device="cuda")[:, None]).abs()).clamp_min(0)
            want = torch.einsum("ig,jh,pgh->pij", hat(S), hat(S), E.view(-1, G, G)).flatten(1) * car.patch_area[some, None] / G ** 2 * math.pi
            row = split.row[some]
            self.assertLess(float((got[row] - want).norm() / want.norm()), .065)                            # (0.053; it was 0.114)
            shaded = E.amin(1) < .5 * E.amax(1)                                 # patches that reach under a thing, or into its shade
            self.assertGreater(int(shaded.sum()), 15)
            self.assertLess(float((got[row] - want)[shaded].norm() / want[shaded].norm()), .2)              # (0.166; it was 0.379)


@unittest.skipUnless(torch.cuda.is_available(), "the kernels run on the GPU")
class ClusterRendererTest(unittest.TestCase):
    def test_the_image_is_that_of_a_link_for_every_two_patches(self):
        with tempfile.TemporaryDirectory() as folder:
            adapter, car = room(folder, lit=True)
            groups, operators = MaterialGroups(adapter, car), {}
            for g, points in groups.representatives(per_group=1, seed=1).items():
                patch, q, scale = points[0]
                operators[g] = AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(adapter, car, patch, q, scale, seed=17)], 64, seed=5 + g)
            spatial = SpatialWeights(car, 7, 5, groups.group_scale, per_node=64, seed=2, stratified=True)
            local = torch.zeros((car.NP, 16), dtype=torch.float32, device="cuda"), ((0., 0., 1.5), 3.)
            made = [FirstHitRenderer(adapter, car, operators, spatial, None, local, links=LINKS, **way) for way in (dict(clusters=False), {})]
            self.assertIsInstance(made[1].coupling.rel, ClusterRelation)                               # (the default)
            self.assertEqual((made[0].unclustered, made[1].unclustered), ("they were not asked for", ""))
            for step in ({}, dict(ball=shift(.8, -.4, .3)), dict(ball=shift(1., -.4, .3), block=shift(0, -.6, 0, 40))):
                adapter.place(car, dict({s.shape_id: np.eye(4) for s in car.specs}, **step))
                light = []
                for r in made:
                    r.update()
                    light.append(sum(r.image(16, k)[1]["H"].sum(1) for k in range(4)))
                a, b = (x.view(8, 4, 12, 4).sum((1, 3)) for x in light)
                self.assertLess(abs(float(b.sum() / a.sum()) - 1), .02)
                self.assertLess(float((a - b).norm() / a.norm()), .06)
            self.assertTrue(made[1].on_kernels)
            for wrong in (dict(tracer="mitsuba"), dict(source="traced", launches=1, packets=16)):     # it needs the scene for kernels, and a generator that reads form factors
                with self.assertRaises(ValueError):
                    FirstHitRenderer(adapter, car, operators, spatial, None, None if "source" in wrong else local, links=LINKS, clusters=True, **wrong)
            for wrong, why in ((dict(tracer="mitsuba"), "Mitsuba was asked for"), (dict(local=None), "form factors")):           # .. else the default links every two patches
                adapter.catch_up()
                r = FirstHitRenderer(adapter, car, operators, spatial, None, wrong.pop("local", local), links=LINKS, **wrong)
                self.assertNotIsInstance(r.coupling.rel, ClusterRelation)
                self.assertIn(why, r.unclustered)
            # an emitter that is edited so that the kernels no longer know the scene: Mitsuba traces from then on, and the links are those of every two patches
            r = made[1]
            adapter.catch_up()
            with mock.patch.object(type(r.tracer), "lights_edited", lambda self: True), mock.patch("coflo.rendering.first_hit.scene_kernel.supported", lambda adapter: (False, "a new light")):
                r.update()
            self.assertIsNone(r.tracer)
            self.assertIn("a new light", r.unclustered)
            self.assertNotIsInstance(r.coupling.rel, ClusterRelation)
            x, y = (float(k.image(16, 3)[1]["H"].sum()) for k in (r, made[0]))
            self.assertLess(abs(x / y - 1), .05)
            made = r = None
            gc.collect()


if __name__ == "__main__":
    unittest.main()
