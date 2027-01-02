"""The relation among the surfaces of a scene without a link for every pair of patches: far-away patches are joined cluster by cluster, close ones are found by rays.

The link relation (coflo.transport.links) has a link, or several, for every two patches that can face each other, however small and far apart they are: 18 M links and 9.4 M entries for the 4,055 patches of the Dining Room, two thirds of
them between patches that a direction bin of the other one's state does not tell from their neighbours. Here the rule by which that relation stops to split a patch is asked also above the patch:

  far    Two things are far enough apart when neither fills more than one direction bin as the other one sees it: a state does not tell the directions within a bin apart (``eps`` and ``eps_r`` bins; less than one on a surface that
         sends whose lobe is narrower). The one that receives is a patch, the one that sends a patch or a cluster of patches of one surface (coflo.transport.clusters). A pair of which this is true, and of the patch with every
         patch of the cluster, stands as one link: one direction, one distance, and the share of sixteen segments that pass. They end at places that the two show each other, one for each sixteenth of the area shown. What each patch of
         a cluster gives to the link is what it shows in its direction (Clusters.seen). A cluster never receives: its patches would all get the same light, and a wall would lose the resolution that they give it
  near   Of two patches that are closer the links of that relation are splits of splits, and each is a guess at how much of the other one is seen, made without its neighbours: together they can fill more than all directions of a patch.
         A ray meets one thing. So every patch looks around by itself: from its 4 x 4 cells one ray each in every direction bin, a thousand a patch, and what the sixteen rays of a bin meet on one patch is one entry (if that patch is not
         far enough away for a link). Which of the cells see it is kept with the entry (``fans``)

Where the light of a far link lies on a patch the rays around the patch tell: in the direction bin that it comes from, a cell whose ray ends on something near does not have it, nor has one on which something lies (coflo.transport.exposure);
the others share out what the link brings (``clear``, ``laid``; cluster_relation.cu, lay_out). Laid evenly on all of a patch, it was missing beside things that stand on a wall or hang there: a dark band as wide as a patch.

Both hold the same numbers as the entries of the other relation, or stand for them: LinkCoupling reads the near ones as it reads links, the far ones by way of the clusters (coflo.transport.coupling_kernel).

What an edit costs. What two patches of one body are to each other, and what of this body stands between them, stays as it is wherever the body goes: the room with all that never moved, a car, a ship that flies as a whole (KernelScene.kinds:
the shapes that never moved, and the largest bodies among the others). So between the patches of each of these the links, what stands in their way, and what the rays of a patch meet of their own body are found once and kept. Those patches "stand" here,
whatever they do in the world, and "the moving shapes" are for each of them all shapes that are not of its body, be it that they move or that it goes past them:

  a link between things that stand passes what it passed, but for what the moving shapes now take of it. Those whose way meets the box of a moving shape ask these shapes alone
  the rays of a patch that stands end where they ended, or before that on a moving shape: the patches with one in their reach ask these shapes alone
  the links from body to body are made anew, but for those that would arrive from where the receiving patch sees nothing but its own body (``looks_out``: found once), and those of the small ones for which nothing is kept; the patches of these look around anew

A shape that leaves the body, moving for the first time or otherwise than the others, leaves what stands: the kept part is made anew without it, once.

The scene must be one for kernels (coflo.physical.scene_kernel) whose surfaces are meshes with atlas charts, or rectangles.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..geometry.mesh_address import mesh_address
from ..physical.cuda_kernel import Program, Told, on_host, upload
from ..physical.ray_kernel import ray_kernel
from ..physical.scene_kernel import REST, STANDING
from .clusters import CELLS, LIFT, Clusters
from .links import DT, Elements, ap_max, azimuth_sectors, rest_frames, rest_poses

LINK, COEF, WIDTH, SEGMENTS = 8, 6, 12, 16      # cluster_relation.cu (SEGMENTS: of a link, and the rays of a direction bin, by default)
MADE, OPEN, ASKED, LOOKED, ENTRIES, NEAR, QUEUE = range(7) # what an update counts (there)
EVERYTHING, OWN, OTHERS = range(3)              # whom a ray asks (there)
STEPS, ROUNDS = 12, 24                          # steps of a lane of ``descend``; rounds of it, at most
LINKS = 1 << 18                                 # links of a launch with rays (sixteen each: the display waits for them)
LOOKS = 1 << 12                                 # patches of a launch with rays (a thousand each)
OUTLOOKS = 1 << 17                              # lanes of a launch of ``looks_out`` (some hundred rays each, at most)
MOVED = 1 << 17                                 # room for the links of the moving shapes, and for the pairs of a round, before one knows how many there are
COARSE = 4.                                     # how many times the solid angle of a direction bin a link may fill where nobody ever looks at the state of its receiver (Spaceship: a third of all links less, the image the same to 95 dB)
SAMPLES, PLACES = 32, 1 << 23                   # of the patches of the scene's triangles: along the edge of a patch; at most in all


def unclustered(carrier):
    """Why there can be no links between clusters of a carrier's patches, or ""."""
    address = mesh_address(carrier)
    strange = [s.shape_id for i, s in enumerate(carrier.specs) if s.kind != "rect" and (address is None or i not in address.surfaces or i in address.untabled)]
    if strange:
        return f"surfaces that are neither rectangles nor meshes in atlas charts with tables ({', '.join(strange[:4])})"
    return "no surface is a mesh in atlas charts" if address is None else f"more than {1 << 15} patches" if carrier.NP > 1 << 15 else ""




class ClusterRelation:
    """The relation of a carrier's surfaces in a KernelScene (see the module text). eps, eps_r, lobe_s: as LinkRelation's. exposure: the Exposure of the carrier, for the covered parts of patches.
    unseen: of every surface whether nobody ever looks at its state: where its patches receive, what stands as one link may fill ``coarse`` times the solid angle.
    segments: of a link (16, 32, 64, 128, 256); rays: of a direction bin (16, 64, 256: one, four, sixteen from every cell of a patch). The fixed samples of the relation, for comparisons (worklog 174): the finer sets
    hold the sixteen (segments 0 .. 15 and rays 0 .. 15 are those of the default, so what the default found of a link or a bin stays true in them). partial: with more than 16 segments, only a link that its first
    sixteen see in part is asked the others; a link of which all sixteen are stopped stays dark though a way be open. ``masks`` [rows of links, 3, segments / 32] (more than 16 segments): the segments as bits:
    those that face each other; those of them that pass (for links between things that stand: what stands); those asked again at the last update.

    data [count, 12], fans [count, 4]: the near part, entries as KernelLinkRelation holds them. links [held, 8]: the far one (cluster_relation.cu): the first ``stood`` between things that stand.
    version counts the states of both. wide, wide_links: rows of the two that a launch goes through: at least as many as there are, and those behind them hold nothing.
    pairs: how shares() holds the share of every patch's directions that every other one fills: "dense": two tables [P, P] (8 P P bytes: 2.5 GB for 17,757 patches); "sparse": the places that something fills alone, and
    never a table (Pairs)."""

    angles, ordered, first = True, False, None
    by_size = True                                                              # the coefficient of an entry counts the cells that see its sender by their size
    r0 = max_r = vis_level = cover_level = 0                                    # an entry lands on the whole patch, where its fan says

    def __init__(self, scene, carrier, eps=1., eps_r=1., lobe_s=None, exposure=None, directions=16, unseen=None, coarse=COARSE, segments=SEGMENTS, rays=SEGMENTS, partial=False, pairs="dense"):
        car, self.scene, self.exposure, address = carrier, scene, exposure, mesh_address(carrier)
        if why := unclustered(car):
            raise ValueError(f"links between clusters: {why}")
        if segments not in (16, 32, 64, 128, 256) or rays not in (16, 64, 256) or (partial and segments == SEGMENTS):
            raise ValueError(f"segments of a link: 16, 32, 64, 128 or 256 (not {segments}); rays of a direction bin: 16, 64 or 256 (not {rays}); partial: with more than 16 segments")
        self.car, self.P, self.NB, dev = car, int(car.NP), int(car.NB), car.device
        self.eps, self.eps_r, self.surf, self.area = eps, eps_r, car.patch_surface, car.patch_area.to(DT)
        self.segments, self.per_bin, self.partial, self._words, self.masks = int(segments), int(rays), bool(partial), 3 * (segments // 32) if segments > SEGMENTS else 0, None
        finer = dict(**({} if segments == SEGMENTS else dict(LINK_SEGMENTS=int(segments))), **({} if rays == SEGMENTS else dict(BIN_RAYS=int(rays))))       # (nothing by default: the program is the one that it was)
        self.program, self.clusters = Program(Path(__file__).with_suffix(".cu"), **finer), Clusters(car, directions)
        obin, tree = 2 * math.pi / self.NB, self.clusters.tree
        lobes = torch.ones(len(car.specs), dtype=DT) if lobe_s is None else torch.as_tensor(lobe_s, dtype=DT).cpu().clamp(1e-6, 1.)
        self._fine, self._wide = lobes.numpy() * eps * obin, eps_r * obin
        times = None if unseen is None else torch.where(torch.as_tensor(unseen, device=dev).bool(), float(coarse), 1.).to(torch.float32)
        self.rule = self.program.struct("Rule", fine=upload(self._fine, torch.float32), wide=self._wide, times=times)
        self.rays, self._kind = self.program.struct("Rays", P=self.P, nz=car.nz, nphi=car.nphi), None
        self.tab = SimpleNamespace(L=2, profile=None if getattr(car, "uniform_measure", True) else torch.cat(Elements._profiles(car, 2), 1))
        self.bends = torch.ones(self.P, dtype=torch.bool, device=dev)
        half = torch.full((self.P,), .5, dtype=DT, device=dev)
        self._frames = torch.stack(rest_frames(car, torch.arange(self.P, device=dev), half, half), 1)                  # point, normal, tangent at the middle of every patch, at rest
        self._see, self._see_again, self._look = (ray_kernel(self.program, k) for k in ("see", "see_again", "look"))
        self._projected = car.bin_projected.to(torch.float32).contiguous()
        self._root = {int(self.clusters.surface[k]): int(k) for k in tree.roots}
        self._open_all, self._state, self._division, self._spots = torch.full((self.P,), 0xffff, dtype=torch.int32, device=dev), None, None, None
        self._link_room, self._entry_room, self._surveyed, self.version = 1 << 16, 1 << 14, None, 0
        self._pending, self._answer, self._counted, self._stats, self._told, self.wide, self.wide_links = None, None, None, None, None, 0, 0
        if pairs not in ("dense", "sparse"):
            raise ValueError(f"pairs: 'dense' or 'sparse', not {pairs!r}")
        self._far = self._F = self._ahead = self._sorted = None                                # (shares)
        self.pairs, self._sparse, self._waits = pairs, None, True              # (shares, without the tables: the Pairs; whether the last update waited for the device)
        self._known = self._blank = False                                       # whether _far is that of the present division; whether _F is a copy of it
        self.update()

    # ------------------------------------------------------------------------------------------------ the poses
    def place_fixed(self, k, to_unit):
        """(An emitting shape that is no surface of the carrier was placed anew: the scene for kernels holds it.)"""
        self._division = None

    def ahead(self, poses=True):
        """Sends off what of update() asks the poses alone, the rays of the links and of the patches: work for a device that has none yet, while the host prepares the rest of a build. update() goes on from
        there. Nothing where more than that has to be done. poses=False: only what does not even ask these, before they are on the device."""
        scene = self.scene
        if self._known and not self._blank and self._F is not None:
            self._F.copy_(self._far)
            self._blank = True
        if scene is None or not poses:
            return
        scene.follow()
        division = scene, scene.divisions
        if self._surveyed is not scene.parts or self._division is None or self._division[0] is not scene or self._division[1] != scene.divisions or self._state[2] == self.car.pose_revision:
            return
        self.settle()
        self._given = scene.given(self.program), self.clusters.given_to(self.program)
        self._begin()
        self._ahead = (*division, self.car.pose_revision), self._send()

    def update(self, wait=True):
        """Brings the relation to the carrier's present poses. Returns what was kept and what was asked. wait=False: returns nothing, and does not wait for the device; what the launches had lanes for is
        there for launches that follow (``wide``, ``wide_links``: rows behind those that were found hold nothing), and settle() has to be asked before their results are used."""
        car, scene, ex = self.car, self.scene, self.exposure
        if scene is None:
            raise ValueError("links between clusters need the scene for kernels, which does not know the present one")
        self._waits = wait
        scene.follow()
        if ex is not None:
            ex.update()
        state = scene, scene.divisions, car.pose_revision, None if ex is None else ex.version
        if self._division is not None and self._state is not None and self._state[0] is scene and self._state[1:] == state[1:]:
            return dict(self.stats, links_asked=0, rays_asked=0) if wait else None
        self._state = state
        self._given = scene.given(self.program), self.clusters.given_to(self.program)
        if self._surveyed is not scene.parts:
            self._survey()
        free = ex is None or not len(ex.partial) and not bool((ex.code[:self.P] == -2).any())
        self._open, self.bare = (self._open_all, None) if free else self._uncovered(ex)
        if self._division is None or self._division[0] is not scene or self._division[1] != scene.divisions:
            self._stand()
            self._division = scene, scene.divisions
        ahead, self._ahead = self._ahead, None
        if ahead is None or ahead[0] != state[:3]:
            self._begin()
            self._move()
        else:
            self._gather(*ahead[1])
        if not wait:
            return None
        self.settle()
        self._views()
        return self.stats

    def _survey(self):
        """The patches of the scene's triangles, sample by sample (cluster_relation.cu, Places), SAMPLES of them along the edge of a patch as large as those of the surface are on the mean. No pose is in it."""
        parts, dev, surface = self.scene.parts, self.car.device, on_host(self.scene.surface)
        x, faces, owner = (v.cpu().numpy() for v in (parts.positions, parts.members["face"], parts.members["owner"]))
        x, surfaces = x.reshape(-1, 3)[faces.reshape(-1, 3)], len(self.car.specs)
        edges = np.stack([np.linalg.norm(x[:, (c + 1) % 3] - x[:, (c + 2) % 3], axis=1) for c in range(3)], 1)           # opposite to each corner
        corner, every = edges.argmax(1), np.arange(len(edges))
        area, of = on_host(self.car.patch_area), self.clusters.surface_of_patch
        size = np.sqrt(np.bincount(of, area, minlength=surfaces) / np.maximum(np.bincount(of, minlength=surfaces), 1))
        mine, fine = surface[owner.reshape(-1)], float(SAMPLES)
        while True:
            # (along the edge from the corner to the next one, which is opposite to the one after that; and the other way round)
            m, k = (np.where(mine < 0, 1, np.clip(np.ceil(edges[every, (corner + c) % 3] * fine / np.maximum(size[np.maximum(mine, 0)], 1e-9)), 1, 0xfff)).astype(np.int64) for c in (2, 1))
            if (m * k).sum() <= PLACES:
                break
            fine *= .8                                                          # (large triangles with very small patches on them)
        first = np.cumsum(m * k) - m * k
        triangle = upload(np.repeat(every.astype(np.int32), m * k), torch.int32)
        of = torch.empty((len(triangle), 2), dtype=torch.int32, device=dev)
        self._places = self.program.struct("Places", first=upload(first, torch.int32), grid=upload(m | k << 12 | corner << 24, torch.int32), of=of)
        # everything where it was loaded, whatever the present poses are: the numbers are then always the same
        car, still = self.car, torch.eye(4, device=dev)[:3].repeat(len(self.scene.shape_ids), 1, 1).contiguous()
        there = torch.stack([torch.as_tensor(s.to_world, dtype=DT).reshape(4, 4) @ (car._charts[i][1].cpu() if i in car._charts else torch.eye(4, dtype=DT)) for i, s in enumerate(car.specs)])
        there = torch.stack((there, torch.linalg.inv(there)), 1)[:, :, :3].contiguous().to(dev)
        scene = self.program.struct("Scene", **dict(self._given[0]._given, pose=still))
        charts = self.program.struct("MeshCharts", **dict(mesh_address(car).given_to(self.program)._given, pose=there))
        self.program.survey(len(triangle), scene, charts, self._places, triangle, of)
        self._surveyed = parts

    def _uncovered(self, ex):
        """[NP] int32: of every patch the cells (as bits) more than half of which no other surface lies on; ``bare`` [NP, CELLS]: the share of each cell on which none does."""
        out, bare = torch.zeros(self.P, dtype=torch.int32, device=self.car.device), torch.empty((self.P, CELLS), dtype=torch.float32, device=self.car.device)
        self.program.uncovered(self.P * CELLS, ex.code, ex.e if len(ex.e) else None, ex.grid, out, bare)
        return out, bare

    # ------------------------------------------------------------------------------------------------ far
    def _pairs(self, receivers, senders):
        """[n, 2] int32 (host): the roots of these surfaces, each receiver with each sender. A surface without a mesh sees nothing of itself."""
        out = [(self._root[a], self._root[b]) for a in receivers for b in senders if a != b or self.car.specs[a].kind == "mesh"]
        return np.array(out, dtype=np.int32).reshape(-1, 2)

    def _counts(self, pairs):
        """[counts] int32 on the device, all 0 but the pairs that ``descend`` starts with."""
        out = np.zeros(QUEUE + ROUNDS + 1, np.int32)
        out[QUEUE] = pairs
        return upload(out, torch.int32)

    def _descend(self, pairs, links, first, tally, queue_room, lanes, outlook=None):
        """Launches the rounds of ``descend`` for these pairs of nodes, ``lanes`` wide (no lane beyond the pairs of a round does anything), without waiting for what they find. The links go to ``links`` from ``first`` on."""
        queues = [torch.empty((queue_room, 2), dtype=torch.int32, device=self.car.device) for _ in range(2)]
        queues[0][:len(pairs)] = pairs
        outlook = self.program.struct("Outlook", kind=None, free=None, ball=None) if outlook is None else outlook
        for k, n in enumerate(lanes):
            self.program.descend(min(n, queue_room), self._given[1], self.rule, outlook, queues[k & 1], queues[1 - (k & 1)], links, first, tally, k, queue_room, len(links) - first, STEPS)

    def _look_from(self, n, some, listed, tally, whom, before, stands, hits, away=None):
        """What n rays meet, of the patches ``some`` or those ``listed``."""
        met = torch.empty((n, 4), dtype=torch.float32, device=self.car.device)
        self._look(n, *self._given, self.rays, some, listed, tally, whom, LIFT, before, met)
        self.program.place(n, self._given[0], self._places, self._given[1], self.rays, some, listed, tally, met, stands, hits, away)

    def _spots_for(self, n):
        if self._spots is None or len(self._spots) < n or len(self._spots) > 4 * n + (1 << 20):         # (the first update of a scene can need many times what the later ones do)
            self._spots = None
            self._spots = torch.empty((n + n // 4 + 1024, 2, self.segments), dtype=torch.int32, device=self.car.device)
        return self._spots

    def _masks_for(self, n):
        """Room for the segments of n links as bits, or None with sixteen segments (they are in the link then)."""
        return torch.zeros((n, self._words), dtype=torch.int32, device=self.car.device) if self._words else None

    def _stand(self):
        """What is found once: the links between the shapes of one body and what of it the segments of each pass; what the rays of its patches meet of it."""
        car, dev, run = self.car, self.car.device, self.program
        kinds = self.scene.surface_kinds
        bodies = [sorted(s for s in self._root if kinds[s] == kind) for kind in sorted(set(kinds.tolist()) - {REST})]
        kinds, surface = np.where(kinds == REST, 0, kinds), self.clusters.surface_of_patch
        self._kind = upload(kinds[surface], torch.int32)
        self.rays.set(kind=self._kind)
        self.links, pairs, queue_room = None, np.concatenate([self._pairs(body, body) for body in bodies] + [np.zeros((0, 2), np.int32)]), 1 << 18
        while True:
            links, tally = torch.empty((self._link_room, LINK), dtype=torch.int32, device=dev), self._counts(len(pairs))
            if len(pairs):
                self._descend(upload(pairs, torch.int32), links, 0, tally, queue_room, [len(pairs)] + [queue_room] * (ROUNDS - 1))
            told = tally.tolist()
            if told[QUEUE + ROUNDS]:
                raise RuntimeError(f"the pairs of clusters are not done after the rounds that they have: {told}")        # (a lane does STEPS steps a round, a tree of 65,536 patches has 17 levels)
            if told[MADE] <= self._link_room and max(told[QUEUE:]) <= queue_room:
                break
            self._link_room, queue_room = max(self._link_room, told[MADE] + told[MADE] // 8), max(queue_room, 2 * max(told[QUEUE:]))
        made, masks, at_once = told[MADE], self._masks_for(told[MADE]), LINKS * SEGMENTS // self.segments
        for first in range(0, made, at_once):
            n = min(made - first, at_once)
            tally[MADE], spots = n, self._spots_for(n)
            run.aim(n, self._given[1], links, first, tally, spots)
            self._see(n, *self._given, self._kind, links, first, tally, spots, LIFT, OWN, None if masks is None else masks[first:], int(self.partial))
        keep = torch.zeros(made, dtype=torch.int32, device=dev)
        run.kept(made, links, keep)
        place = torch.cumsum(keep, 0, dtype=torch.int32)
        self.stood = int(place[-1]) if made else 0
        self._stood_links = torch.empty((self.stood, LINK), dtype=torch.int32, device=dev)
        run.gather_links(made, links, keep, place, self._stood_links)
        # receiver after receiver, and there by the direction from which the light comes: the lanes of the coupling that write at one place then lie together (0.54 -> 0.43 ms a frame, Dining Room)
        order = torch.argsort(self._stood_links[:, 0].long() << 32 | self._stood_links[:, 2].long() & 0xffffffff)
        self._stood_links = self._stood_links[order].contiguous()
        self._stood_masks, self.masks = None if masks is None else masks[keep.bool()][order].contiguous(), None
        del masks
        self._spots, self._stood_spots = None, None
        if self.segments == SEGMENTS:
            self._aim_stood()                                                   # (with more segments: when a shape that moves first asks for them. They are 2 KB a link with 256)
        self._known, self._blank, self._used = False, False, torch.zeros((2, self.clusters.N), dtype=torch.bool, device=dev)
        run.mark(self.stood, self._stood_links, self.clusters.N, self._used)
        # near: what the rays of the standing patches meet of what stands
        self._still, self._moves = np.flatnonzero(kinds[surface]), np.flatnonzero(kinds[surface] == 0)
        rays, looks = self.NB * self.per_bin, max(LOOKS * SEGMENTS // self.per_bin, 1)
        self.hits_stood, self.away = torch.full((self.P, rays, 2), -1, dtype=torch.int32, device=dev), torch.zeros((self.P, rays), dtype=torch.float32, device=dev)
        for some in np.array_split(self._still, -(-len(self._still) // looks) or 1):
            self._look_from(len(some) * rays, upload(some, torch.int32), None, None, OWN, None, None, self.hits_stood, self.away)
        self.hits = self.hits_stood.clone()
        # .. and which ways lead out of their body (of the shapes that never moved: all around them; nothing is outside)
        D, of = self.clusters.T ** 2, np.flatnonzero(kinds[surface] > STANDING)
        self._free = torch.full((self.P, D // 32), -1, dtype=torch.int32, device=dev)
        self._free[upload(of, torch.long)] = 0
        for some in np.array_split(of, -(-len(of) * D // OUTLOOKS) or 1):
            ray_kernel(run, "looks_out")(len(some) * D, *self._given, self._kind, upload(some, torch.int32), LIFT, self._free)
        self._reach_around()
        # for the updates: the pairs of surfaces that are not done once, the rays of the moving patches, and how wide the launches were
        self._pairs_moved = self._pairs(self._root, self._root)
        of = kinds[self.clusters.surface[self._pairs_moved]]
        self._pairs_moved = self._pairs_moved[(of[:, 0] != of[:, 1]) | (of[:, 0] == 0)].copy()
        self._pairs_given, self._moves_given = upload(self._pairs_moved, torch.int32), upload(self._moves, torch.int32)
        self._loose = upload(np.flatnonzero(kinds[surface] != STANDING), torch.long)
        self._near_now, self._told = torch.zeros(self.P, dtype=torch.uint8, device=dev), None                     # (as many lanes as at the last update do not say anything of this one)

    def _aim_stood(self):
        """Where the segments of the links between things that stand end: a matter of the clusters at rest, found once."""
        self._stood_spots = torch.empty((max(self.stood, 1), 2, self.segments), dtype=torch.int32, device=self.car.device)
        for first in range(0, self.stood, 1 << 22):
            self.program.aim_stood(min(self.stood - first, 1 << 22), self._given[1], self._stood_links, first, self._stood_spots)

    def _reach_around(self):
        """How far from a standing patch something of a moving shape can matter to what its rays find near it: as far as the farthest near thing that one of them meets of what stands (it could come before that), and as far as a patch of
        that shape is near. On the host: [standing patches, boxes of the moving shapes] that reach."""
        C, middle = self.clusters, self.clusters.middle[:self.P]
        hit = self.hits_stood[..., 0]
        s = torch.where(hit != -1, (hit >> 16) & 0xffff, 0)
        area, fine = self.area.to(torch.float32), upload(self._fine, torch.float32)[self.surf]
        d2 = ((middle[s] - middle[:, None]) ** 2).sum(2)
        size = lambda a: a / (d2 + a / math.pi)
        near = (hit != -1) & ((size(area[s]) > fine[s]) | (size(area[:, None]) > self._wide))
        seen = torch.where(near, self.away, 0.).amax(1).cpu().numpy()
        area, fine, ball, surface = on_host(self.car.patch_area), self._fine[C.surface_of_patch], C.ball[:self.P].cpu().numpy(), C.surface_of_patch
        until = lambda a, limit: np.sqrt(a * np.maximum(1 / limit - 1 / math.pi, 0))                    # the distance from which on so large a thing is far
        shapes, on = self.scene.body_boxes()[1], on_host(self.scene.surface)
        farthest = {k: until(area[surface == on[k]], fine[surface == on[k]]).max(initial=0.) for k in set(shapes.tolist())}
        of_shape = np.array([farthest[k] for k in shapes.tolist()])
        self._box_kinds = upload(self.scene.kinds[shapes], torch.int32) if len(shapes) else None
        own = np.maximum(seen + ball[:, 3], until(area, self._wide))
        reach = np.maximum(own[:, None], of_shape[None])
        own_box = self.scene.surface_kinds[surface][:, None] == self.scene.kinds[shapes][None]
        reach_of = np.where(own_box | (on_host(self._kind) == 0)[:, None], -1., reach)
        self._around = upload(reach_of, torch.float32).contiguous()
        kind = self.scene.surface_kinds[surface]
        largest = {k: ball[(kind != k) | (kind == REST), 3].max(initial=0.) for k in set(kind.tolist())}                         # (the ball of a patch of another body)
        self._limit = upload(reach_of.max(1, initial=0.) + ball[:, 3] + np.array([largest[k] for k in kind.tolist()]), torch.float32)          # .. along a ray, which goes from a cell to some place of the other patch

    def _begin(self):
        """What the rays of the moving patches meet (no more than the poses is asked for it: the device has this to do meanwhile), the boxes of the shapes, and which patches have one of another body in their reach, now or at the last
        update."""
        self._look_from(len(self._moves) * self.NB * self.per_bin, self._moves_given, None, None, EVERYTHING, None, None, self.hits)
        boxes, shapes, moving = self.scene.body_boxes(2 * LIFT)
        if self._sorted is None or self._sorted[0] is not shapes:                                       # the boxes body after body: (whose they are, their order, the bodies, the first of each)
            kinds = self.scene.kinds[shapes]
            order = np.argsort(kinds, kind="stable")
            which, first = np.unique(kinds[order], return_index=True)
            own = [(b, i) for i, b in enumerate(np.round(np.log2(np.maximum(which, 1))).astype(int)) if b and which[i] == 1 << b]
            self._sorted = shapes, order, first, np.array([b for b, _ in own], dtype=np.int64), np.array([i for _, i in own], dtype=np.int64)
        _, order, first, own, rows = self._sorted
        balls = np.zeros((8, 4))
        if len(own):
            low, high = np.minimum.reduceat(boxes[order, :3], first)[rows], np.maximum.reduceat(boxes[order, 3:], first)[rows]
            balls[own, :3], balls[own, 3] = (low + high) / 2, np.sqrt(((high - low) ** 2).sum(1)) / 2
        self._outlook = self.program.struct("Outlook", kind=self._kind, free=self._free, ball=upload(balls, torch.float32))
        self._movers, self._boxes = self.program.struct("Bodies", boxes=upload(boxes, torch.float32) if len(boxes) else None, kind=self._box_kinds, count=len(boxes), moving=moving), len(boxes)
        self._near, self._near_many = torch.empty(self.P, dtype=torch.int32, device=self.car.device), torch.zeros(1, dtype=torch.int32, device=self.car.device)
        self.program.reached(self.P, self._given[1], self._around, self._movers, self._near_now, self._near, self._near_many)

    def _move(self):
        """What the moving shapes make of the relation at the present poses."""
        self._gather(*self._send())

    def _send(self):
        """The links and the rays that the moving shapes concern. The launches are as wide as those of the last update and an eighth more. Returns what _gather asks."""
        dev, run, stood, C = self.car.device, self.program, self.stood, self._given[1]
        movers, rays = self._movers, self.NB * self.per_bin
        wide = lambda k, most, first=None: min(most, first or most) if self._told is None else min(most, self._told[k] + self._told[k] // 4 + 8192)
        made, open_, asked, looked = wide(MADE, 1 << 26, MOVED), wide(OPEN, stood), wide(ASKED, stood), wide(LOOKED, self.P * rays, LOOKS * self.per_bin)
        queue = MOVED if self._told is None else max(MOVED, 2 * max(self._told[QUEUE:]))
        if self.links is None or len(self.links) < stood + made:
            self.links = torch.empty((stood + made + made // 4, LINK), dtype=torch.int32, device=dev)
            self.links[:stood] = self._stood_links
            if self._words:
                self.masks = self._masks_for(len(self.links))
                self.masks[:stood] = self._stood_masks
        tally, near = self._counts(len(self._pairs_moved)), self.P if self._told is None else min(self.P, self._told[NEAR] + self._told[NEAR] // 4 + 64)
        tally[NEAR] = self._near_many[0]                                        # (found once for these poses, also where the launches are sent off a second time)
        list_, some, picked = (torch.empty(max(k, 1), dtype=torch.int32, device=dev) for k in (stood, stood, self.P * rays))
        if self._stood_spots is None and self._boxes:                           # (no link is reviewed where no shape moves: nobody reads them then)
            self._aim_stood()
        run.pick(near * rays, C, self.rays, self._near, self._limit, movers, self.hits_stood, self.away, self.hits, picked, tally)
        run.review(stood, C, self._kind, self.links, movers, list_, tally)
        if self._told is None:                                                  # nothing is known of this scene yet: the host asks, once, rather than make room for every link that stands
            open_ = asked = min(stood, int(tally[OPEN]) + 1)
        rounds = ROUNDS // 2 if self._told is None else min(ROUNDS, max(2, sum(k > 0 for k in self._told[QUEUE:]) + 1))
        queues = [wide(QUEUE + k, queue) for k in range(1, rounds)]
        if len(self._pairs_moved):
            self._descend(self._pairs_given, self.links, stood, tally, max(queue, len(self._pairs_moved)), [len(self._pairs_moved)] + queues, self._outlook)
        spots = self._spots_for(made)[:made]
        run.aim_again(open_, C, self._kind, self.links, list_, movers, tally, self._stood_spots, some, self.masks)
        run.aim(made, C, self.links, stood, tally, spots)
        self._look_from(looked, None, picked, tally, OTHERS, self.away, self.hits_stood, self.hits)
        self._see_again(asked, *self._given, self._kind, self.links, some, tally, self._stood_spots, LIFT, self.masks)
        self._see(made, *self._given, self._kind, self.links, stood, tally, spots, LIFT, EVERYTHING, None if self.masks is None else self.masks[stood:], int(self.partial))
        return tally, (list_, tally, open_), dict(made=made, open=open_, asked=asked, looked=looked, near=near, queues=queues, rounds=rounds)

    def _gather(self, tally, reviewed, pending):
        """The entries of what the rays met, by the parts of the patches that nothing covers now. What the launches found is on its way to the host then (settle)."""
        dev, run, stood, C, bins, made = self.car.device, self.program, self.stood, self._given[1], self.P * self.NB, pending["made"]
        counts = torch.empty(bins, dtype=torch.int32, device=dev)
        if not hasattr(self, "clear"):                                          # [NP, NB]: which cells of a patch see past what is near, bin by bin; [NP, T T]: what the light of its links counts for there;
            self.clear, self.laid = torch.full((self.P, self.NB), -1, dtype=torch.int32, device=dev), torch.empty((self.P, self.clusters.T ** 2), dtype=torch.float32, device=dev)
            self._laid, self._opened = torch.zeros(self.P, dtype=torch.bool, device=dev), self._open                  # .. the patches for which that is there; for which open cells
        other, self._opened = (self._open != self._opened).index_fill_(0, self._loose, True), self._open       # (a patch of a moving shape: its normals come out differently in their last bits)
        run.count(bins, C, self.rule, self.rays, self.hits, self._open, self.bare, counts, self.clear, other)
        ends = torch.cumsum(counts, 0, dtype=torch.int32)
        if not hasattr(self, "data"):
            self.data, self.fans = (torch.empty((self._entry_room, k), dtype=torch.int32, device=dev) for k in (WIDTH, 4))
        run.tell(bins, C, self.rule, self.rays, self.hits, self._open, self.bare, ends, len(self.data), self.data, self.fans)
        tally[ENTRIES] = ends[-1]
        self.wide, self.wide_links = len(self.data) if self._told is None else min(len(self.data), self._told[ENTRIES] + self._told[ENTRIES] // 8 + 1024), stood + made
        run.close(self.wide, tally[ENTRIES:ENTRIES + 1], WIDTH, 0, -1, self.data)               # (nothing arrives by such an entry, and nothing comes by such a link)
        run.close(made, tally[MADE:MADE + 1], LINK, COEF, 0, self.links[stood:])
        self.used = self._used.clone()                                          # [2, nodes]: whether a link arrives at a node (a patch, always); whether one leaves it
        run.mark(made, self.links[stood:], self.clusters.N, self.used)
        self._laid &= ~other
        run.lay_out(self.laid.numel(), C, self._open, self.clear, self.NB, self.used, self._laid, self.laid)
        self._laid |= self.used[0, :self.P]
        self._answer = Told(tally, self._answer)
        self._reviewed, self._pending = reviewed, pending
        self.version += 1

    def settle(self):
        """Waits until the device has come to the end of the last update. Returns whether its launches had lanes and room for all that they found. If not the relation is made anew, now with enough of them,
        and whoever used it since has to ask again. The same of the places of shares() without the tables (Pairs): where the last ones had too little room, the relation counts as another one (version), so that
        they are asked for again."""
        held = self._settled()
        if self._sparse is not None:
            if not held:                                                        # (the relation itself was made anew: how many places it fills is asked, not taken from the one that was cut short)
                self._sparse.forget()
                return False
            known = self._sparse.short
            if not self._sparse.settle():
                self.version += not known
                return False
        return held

    def _settled(self):
        first = True
        for _ in range(ROUNDS):
            if self._pending is None:
                return first
            had, self._pending = self._pending, None
            told = self._answer.numbers().tolist()
            enough = (told[MADE] <= had["made"] and told[OPEN] <= had["open"] and told[ASKED] <= had["asked"] and told[LOOKED] <= had["looked"] and told[NEAR] <= had["near"] and (had["rounds"] == ROUNDS or not told[QUEUE + had["rounds"]])
                      and all(told[QUEUE + k] <= had["queues"][k - 1] for k in range(1, had["rounds"])) and told[ENTRIES] <= self.wide)
            self._told = told
            if told[ENTRIES] > len(self.data):
                del self.data, self.fans
                self._entry_room = told[ENTRIES] + told[ENTRIES] // 8 + 1024
            if enough:
                self._counted = self.stood + told[MADE], told[ENTRIES]
                self._stats = dict(links=self._counted[0], links_kept=self.stood, links_made=told[MADE], links_asked=told[ASKED] + told[MADE], links_reviewed=told[OPEN], entries=self._counted[1],
                                   leaves=self._counted[0], rays_asked=told[LOOKED] + len(self._moves) * self.NB * self.per_bin)
                return first
            first = False
            self._move()
        raise RuntimeError(f"an update that finds more at every attempt: {self._told}")

    @property
    def held(self):
        """How many links there are: rows of ``links``, some of which bring nothing."""
        self.settle()
        return self._counted[0]

    @property
    def count(self):
        """How many entries there are: rows of ``data``."""
        self.settle()
        return self._counted[1]

    @property
    def stats(self):
        """What the last update kept and asked."""
        self.settle()
        return self._stats

    # ------------------------------------------------------------------------------------------------ what follows from it
    def _views(self):
        whole = self.data[:self.count]
        self.row, self.col, self.cell, self.sender, self.owner = (whole[:, k] for k in range(5))
        real = whole.view(torch.float32)
        self.coef, self.ang = real[:, 5], real[:, 6:12]

    def shares(self, P):
        """F [P, P]: the share of the directions of patch r, in projected solid angle, that patch s fills (LinkCoupling.form_factors). The same tensor at every call: a call writes over what the one before returned, and so
        does ahead() (a gigabyte for 16,000 patches). With pairs="sparse": a Pairs, always the same one, which a call fills anew: the places that something fills, with the same products F @ x and sums F.sum(1) but
        for the order in which the numbers are added. After an update that did not wait for the device, settle() says whether it had room for them."""
        if self.pairs == "sparse":
            if self._sparse is None or self._sparse.P != P:
                self._sparse, self._known = Pairs(self, P), False
            if not self._known:                                                 # (what stands is another set of links: the rest is too, and how many places it fills is asked as at the first time)
                self._sparse.stand()
                self._sparse.forget()
                self._known = True
            self._sparse.move()
            while self._waits and not self._sparse.settle():
                self._sparse.move()
            return self._sparse
        run, C, (list_, tally, open_) = self.program, self._given[1], self._reviewed
        if self._F is None or len(self._F) != P:
            self._far = self._F = None
            self._far, self._F, self._known = *(torch.empty((P, P), dtype=torch.float32, device=self.car.device) for _ in range(2)), False
        if not self._known:                                                     # what the links between things that stand bring, with nothing in their way that moves
            self._far.zero_()
            run.far_factors(self.stood, C, self._stood_links, self._far)
            self._known, self._blank = True, False
        F = self._F if self._blank else self._F.copy_(self._far)
        self._blank = False
        run.near_factors(self.wide, self.data, self.NB, P, self._projected, F)
        run.far_changes(open_, C, self.links, list_, tally, F)
        run.far_factors(self.wide_links - self.stood, C, self.links[self.stood:], F)
        return F

    def patch_frames(self):
        """(centre, normal, tangent, binormal), float64, of every patch at the present poses."""
        pose = rest_poses(self.car)[self.surf]
        x = torch.einsum("nij,nkj->nki", pose[:, :3, :3], self._frames)
        point, n, t = x[:, 0] + pose[:, :3, 3], x[:, 1], x[:, 2]
        return point, n, t, torch.linalg.cross(n, t)

    def nbytes(self):
        held = (self.data, self.fans, self.links, self._stood_links, self.hits, self.hits_stood, self.away, self.clusters.seen, self.clusters.cells, self.clusters.shows)
        return sum(x.numel() * x.element_size() for x in held)

    def segment_counts(self):
        """[held, 2, levels] int64: of every link how many of its segments face each other and how many of them pass, as the first 16, 32, .. of them say (the coarser sets within the finer one: levels = 1 with
        sixteen segments). For the links between things that stand: what stands alone is in their way here."""
        self.settle()
        links, dev = self.links[:self.held], self.car.device
        if not self._words:
            bits = links[:, 5].long() & 0xffffffff
            count = lambda half: ((half[:, None] >> torch.arange(SEGMENTS, device=dev)) & 1).sum(1)
            return torch.stack((count(bits >> 16), count(bits & 0xffff)), 1)[:, :, None]
        words, levels, out = self._words // 3, (self.segments // SEGMENTS).bit_length(), []
        for some in self.masks[:self.held].split(1 << 16):                      # (a bit becomes a number here: not all links at once)
            bits = ((some.view(len(some), 3, words)[:, :2, :, None] >> torch.arange(32, device=dev)) & 1).view(len(some), 2, words * 32).cumsum(2)
            out.append(bits[:, :, [SEGMENTS * (1 << k) - 1 for k in range(levels)]].long())
        return torch.cat(out) if out else torch.zeros((0, 2, levels), dtype=torch.long, device=dev)


class Pairs:
    """F [P, P] of ClusterRelation.shares without its empty places, and without ever making the table: for every patch that receives (a row) the patches that send (col, 16 bits) and their shares (val), one after
    the other; ``begin`` [P + 1] says where the rows begin. The kernels that fill the table are asked twice, first for how many places each row needs. A pair may stand there more than once (two entries of one
    patch in two direction bins of the other): the shares add up in the product as they do in the table. Six bytes a place: BMW27 (17,757 patches, a tenth of the pairs filled) 0.2 GB in place of 2.5.

    Two parts, as the tables are two. What the links between things that stand bring with nothing in their way that moves (``stand``: made once for a division of the scene into bodies, and kept through every
    edit), and what an update made: the entries of the near patches, what the reviewed links bring more or less, the links of the moving shapes (``move``: every update; room as for the last one and an eighth
    more, and settle() says whether that was enough). The host asks how many places there are, and waits for the answer, the first time, when what stands has changed, and after an update of the relation
    or of these places that had too little room. An update that was cut short is composed once more by the renderer, and what the learned factors took from the first composition they keep within their
    tolerance (KeptFactors): the fewer such compositions, the better.

    F @ x for x [P, d] (float32, no gradient), F.sum(1) and F.to(..) are what the generator asks of the table (coflo.transport.generator.GlobalGenerator.tokens, LinkCoupling.form_factors, PatchGeometry.from_dict)."""

    def __init__(self, rel, P):
        dev = rel.car.device
        if P > 1 << 16:
            raise ValueError(f"the number of a patch has sixteen bits here: {P} patches are too many")
        self.rel, self.P, self.shape, self.dtype, self.device = rel, P, (P, P), torch.float32, dev
        self.begin0 = self.col0 = self.val0 = self.sums0 = self.col1 = self.val1 = None
        self.begin1, self._count = (torch.zeros(P + 1, dtype=torch.int32, device=dev) for _ in range(2))
        self._next, self.sums = torch.zeros(P, dtype=torch.int32, device=dev), torch.zeros(P, dtype=torch.float32, device=dev)
        self.stood, self.total, self.short, self._pending, self._answer = 0, None, False, None, None      # places of what stands; of the last update that is known; whether those had too little room

    def stand(self):
        """The places of the links between things that stand (ClusterRelation._stood_links). Waits for the device, to know how many they are."""
        rel, run, C, dev = self.rel, self.rel.program, self.rel._given[1], self.device
        count = torch.zeros(self.P + 1, dtype=torch.int32, device=dev)
        run.far_pairs_count(rel.stood, C, rel._stood_links, None, None, count)
        self.begin0 = torch.cumsum(count, 0, dtype=torch.int32)
        self.col0 = self.val0 = None
        self.stood = n = int(self.begin0[-1])
        self.col0, self.val0, self.sums0 = torch.empty(max(n, 1), dtype=torch.int16, device=dev), torch.empty(max(n, 1), dtype=torch.float32, device=dev), torch.empty(self.P, dtype=torch.float32, device=dev)
        self._next.copy_(self.begin0[:-1])
        run.far_pairs(rel.stood, C, rel._stood_links, None, None, self._next, n, self.col0, self.val0)
        run.pairs_sums(self.P, self.begin0, n, self.val0, None, self.sums0)

    def move(self):
        """The places of what the last update of the relation made. Does not wait for the device where the number of the last ones is known."""
        rel, run, C, dev, P = self.rel, self.rel.program, self.rel._given[1], self.device, self.P
        (list_, tally, open_), moved, made = rel._reviewed, rel.links[rel.stood:], rel.wide_links - rel.stood
        run.near_pairs_count(rel.wide, rel.data, rel.NB, self._count.zero_())
        run.far_pairs_count(open_, C, rel.links, list_, tally, self._count)
        run.far_pairs_count(made, C, moved, None, None, self._count)
        torch.cumsum(self._count, 0, dtype=torch.int32, out=self.begin1)
        if self.total is None:                                                  # nothing is known of this scene yet: the host asks, once
            self.total = int(self.begin1[-1])
        want = self.total + self.total // 8 + 4096
        if self.col1 is None or len(self.col1) < want or len(self.col1) > 4 * want + (1 << 20):
            torch.cuda.synchronize()                                            # (whoever reads the old ones in another stream)
            self.col1 = self.val1 = None
            self.col1, self.val1 = torch.empty(want + want // 8, dtype=torch.int16, device=dev), torch.empty(want + want // 8, dtype=torch.float32, device=dev)
        room = len(self.col1)
        self._next.copy_(self.begin1[:-1])
        run.near_pairs(rel.wide, rel.data, rel.NB, rel._projected, self._next, room, self.col1, self.val1)
        run.far_pairs(open_, C, rel.links, list_, tally, self._next, room, self.col1, self.val1)
        run.far_pairs(made, C, moved, None, None, self._next, room, self.col1, self.val1)
        run.pairs_sums(P, self.begin1, room, self.val1, self.sums0, self.sums)
        self._answer = Told(self.begin1[P:], self._answer)
        self._pending, self.short = room, False

    def forget(self):
        """Nothing is known any more of how many places an update fills: the next move() asks the device, and waits for it."""
        self.total, self.short, self._pending = None, False, None

    def settle(self):
        """Waits until the device has said how many places the last move() found. Returns whether it had room for them; if not, the next one has."""
        if self._pending is not None:
            room, self._pending = self._pending, None
            self.total = int(self._answer.numbers()[0])
            self.short = self.total > room
        return not self.short

    def __matmul__(self, x):
        if x.dim() != 2 or len(x) != self.P or x.dtype != torch.float32 or not x.is_cuda:
            raise TypeError(f"the pairs of {self.P} patches times [{self.P}, d] numbers of float32 on the device, not {tuple(x.shape)} of {x.dtype} on {x.device}")
        if x.requires_grad and torch.is_grad_enabled():
            raise RuntimeError("no gradient passes the pairs without their table (ClusterRelation(pairs='dense') has one)")
        x, d = x.detach().contiguous(), x.shape[1]
        y = torch.empty_like(x)
        parts = self.begin0, self.col0, self.val0, self.begin1, len(self.col1), self.col1, self.val1, x, y
        if d % 4 == 0 and x.data_ptr() % 16 == 0 and y.data_ptr() % 16 == 0:
            self.rel.program.pairs_times(self.P * (d // 4), d, *parts)
        else:
            self.rel.program.pairs_times_one(self.P * d, d, *parts)
        return y

    def sum(self, dim):
        if dim not in (1, -1):
            raise ValueError("the pairs have the sums of their rows alone")
        return self.sums.clone()

    def to(self, *args, **kwargs):
        return self

    def float(self):
        return self

    @property
    def places(self):
        """How many places are filled (a pair that stands there twice counts twice). Waits for the device."""
        if not self.settle():
            raise RuntimeError("the pairs had too little room: shares() once more")
        return self.stood + self.total

    def dense(self):
        """The table [P, P] itself, for comparisons: this makes it."""
        P, F = self.P, torch.zeros(self.P ** 2, dtype=torch.float32, device=self.device)
        for begin, col, val, n in ((self.begin0, self.col0, self.val0, self.stood), (self.begin1, self.col1, self.val1, self.places - self.stood)):
            rows = torch.repeat_interleave(torch.arange(P, device=self.device), (begin[1:] - begin[:-1]).long())
            F.index_add_(0, rows * P + (col[:n].long() & 0xffff), val[:n])
        return F.view(P, P)

    def cpu(self):
        return self.dense().cpu()

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in (self.begin0, self.col0, self.val0, self.sums0, self.begin1, self.col1, self.val1, self._count, self._next, self.sums) if x is not None)


# ---------------------------------------------------------------------------------------------------- on tensors, for dense states: the reference of the kernels
def around(x, y, T):
    """The four texels around a place on the map of directions, and their weights [n, 4] (clusters.cuh, Four)."""
    def texel(i, j):
        out = (i < 0) | (i >= T)
        i, j = torch.where(i < 0, -1 - i, torch.where(i >= T, 2 * T - 1 - i, i)), torch.where(out, T - 1 - j, j)
        out = (j < 0) | (j >= T)
        i, j = torch.where(out, T - 1 - i, i), torch.where(j < 0, -1 - j, torch.where(j >= T, 2 * T - 1 - j, j))
        return i * T + j
    i, j = x.floor().long(), y.floor().long()
    a, b = x - i, y - j
    return torch.stack([texel(i + k, j + l) for k in (0, 1) for l in (0, 1)], 1), torch.stack(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), 1)


def middles_of(T, device):
    """[T T, 3]: the directions of the texels."""
    k = torch.arange(T * T, device=device)
    u, v = (2 * torch.div(k, T, rounding_mode="floor") + 1.) / T - 1, (2 * (k % T) + 1.) / T - 1
    z, sign = 1 - u.abs() - v.abs(), lambda w: torch.where(w < 0, -1., 1.)
    d = torch.stack((torch.where(z < 0, (1 - v.abs()) * sign(u), u), torch.where(z < 0, (1 - u.abs()) * sign(v), v), z), 1)
    return d / d.norm(dim=1, keepdim=True)


def _reached(rel):
    """[NP, T T, CELLS]: what every cell of a patch takes of the light that its links bring from the direction of a texel, on tensors (the kernels lay_out and coupling_kernel.cu, Reached): the area that it shows
    there if nothing near is in its way, taken so that the patch has as much as its links say, but for the parts on which something lies."""
    C, dev = rel.clusters, rel.car.device
    numbers = torch.arange(CELLS, device=dev)
    turned = torch.einsum("nji,dj->ndi", C.turn[rel.surf], middles_of(C.T, dev))                                         # [P, D, 3], in the world
    area = torch.einsum("pkc,pdc->pdk", C.cell[:, :, 3:6], turned).clamp_min(0) * (rel.area.float()[:, None] * C._fixed["share"])[:, None]
    area = area * ((C.cells[:rel.P * C.T ** 2].view(rel.P, -1).long()[:, :, None] >> numbers) & 1)
    open_, bins = rel._open.long()[:, None], C.bins.long()
    clear = torch.where(bins == -1, open_, torch.gather(rel.clear.long(), 1, torch.where(bins == -1, 0, bins >> 24)).where(bins != -1, open_))
    free, seen, bare = (((x[:, :, None] >> numbers) & 1) * area for x in (clear, clear & open_, open_.expand_as(clear)))
    whole, some, least = (x.sum(2, keepdim=True) for x in (area, seen, bare))
    out = torch.where(some > 0, free * (whole / some.clamp_min(1e-30)), bare * (whole / least.clamp_min(1e-30)))
    return out if rel.bare is None else out * rel.bare[:, None]


def crossed(coupling, outgoing, incident, seen=False, chunk=1 << 18):
    """incident += what the links between clusters of coupling.rel (ClusterRelation) bring, for dense states: the steps of the kernels radiate, rise, cross_over, fall and fall_directed (coupling_kernel.cu) on tensors. seen: as LinkCoupling.apply."""
    rel, car = coupling.rel, coupling.car
    C, P, NB, nz, nphi, dev = rel.clusters, rel.P, rel.NB, car.nz, car.nphi, car.device
    D, shows, row_patch = C.T ** 2, C.by_rows(C.seen), C.patch_of_row
    row_node = torch.repeat_interleave(torch.arange(C.N, device=dev), upload(C.tree.size, torch.long))
    # what the patches send in the directions that they face
    on = torch.nonzero(C.bins.view(-1) != -1)[:, 0]
    p, way = torch.div(on, D, rounding_mode="floor"), C.bins.view(-1)[on].long() & 0xffffffff
    bins, z, turn = way >> 24, ((way >> 12 & 4095) + .5) / 4096, ((way & 4095) + .5) / 4096
    none = torch.zeros_like(on)
    faces = SimpleNamespace(col=p * NB + bins, sender=none, ang=torch.stack((z, z, z, z, z, turn), 1).float())
    sent = torch.zeros((P * D, 3), dtype=torch.float32, device=dev)
    sent[on] = coupling.radiance(outgoing, relation=faces)
    shown = torch.zeros((C.N, D, 3), dtype=torch.float32, device=dev).index_add_(0, row_node, shows[:, :, None] * sent.view(P, D, 3)[row_patch])
    # the links
    links = rel.links[:rel.held].long()
    coef = rel.links[:rel.held, 6].contiguous().view(torch.float32)
    k = torch.nonzero(coef > 0)[:, 0]
    place = lambda way: around((way >> 16 & 0xffff) * (C.T / 65535) - .5, (way & 0xffff) * (C.T / 65535) - .5, C.T)
    (at_r, w_r), (at_s, w_s) = place(links[k, 2]), place(links[k, 3])
    E = coef[k, None] * (w_s[:, :, None] * shown.view(-1, 3)[links[k, 1, None] * D + at_s]).sum(1)
    arrives = torch.zeros((P * D, 3), dtype=torch.float32, device=dev).index_add_(0, (links[k, 0, None] * D + at_r).view(-1), (w_r[:, :, None] * E[:, None]).view(-1, 3).float()).view(P, D, 3)
    # the light that each patch takes from a direction, and with ``seen`` each of its cells
    L, cells = _reached(rel)[..., None] * arrives[:, :, None], 2 << 16 | torch.arange(4, device=dev).repeat_interleave(4) << 8 | torch.arange(4, device=dev).repeat(4)
    if not seen:
        L, cells = L.sum(2, keepdim=True), torch.zeros(1, dtype=torch.long, device=dev)
    # each direction is the box of its texel's solid angle in the bins of the patch
    ring, sector = torch.div(bins, nphi, rounding_mode="floor"), bins % nphi
    y0, y1 = ring / nz, (ring + 1) / nz
    cosine, centre = (y0 ** 2 + z * (y1 ** 2 - y0 ** 2)).sqrt(), (sector + turn) / nphi
    omega = 4 * math.pi / D
    wide = (math.sqrt(omega) / 2 / (1 - cosine ** 2).clamp_min(0).sqrt().clamp_min(.05) / (2 * math.pi)).clamp(max=ap_max(nphi))
    high = omega / (4 * wide * 2 * math.pi)
    rings = torch.arange(nz, device=dev)
    lo, hi = (cosine - high).clamp(0, 1)[:, None], (cosine + high).clamp(0, 1)[:, None]
    a, b = torch.maximum(lo, rings / nz), torch.minimum(hi, (rings + 1) / nz)
    share, measure = torch.where(b > a, b ** 2 - a ** 2, 0.) / (hi ** 2 - lo ** 2), (2 * rings + 1) / nz ** 2
    of, sectors, part, middle, half = azimuth_sectors(centre.to(DT), wide.to(DT), nphi)
    j, r = torch.nonzero(share[of] * part[:, None] > 1e-6, as_tuple=True)
    i = of[j]
    row = p[i] * NB + r * nphi + sectors[j]
    boxes = SimpleNamespace(row=row, coef=(share[i, r] * part[j] / (rel.area[p[i]] * car.bin_projected[row % NB])).float(),
                            ang=torch.stack((((b ** 2 + a ** 2) / 2 - (rings / nz) ** 2)[i, r] / measure[r], (b ** 2 - a ** 2)[i, r] / measure[r] / 2, middle[j], half[j], middle[j], middle[j]), 1).float())
    n, K = len(row), len(cells)
    boxes = SimpleNamespace(**{name: x.repeat_interleave(K, 0) for name, x in vars(boxes).items()})
    boxes.cell = cells.repeat(n)
    return coupling._deposit(L.view(P * D, K, 3)[on[i]].reshape(-1, 3), None, incident, chunk, relation=boxes, cells=boxes.cell)
