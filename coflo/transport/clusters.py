"""Clusters of patches: what of a surface can stand as one thing for somebody far enough away.

A chair is a hundred patches, and another chair three metres away sees them within less than a direction bin of its states: one direction and one distance do for all of them. What a link between
two such things needs to know of each belongs to the thing itself and to no pose, no light and no place of anything else:

  tree     the patches of a surface in a binary tree. The two parts of a node are the halves of its patches along the longest side of the box around their middles. A node is a ball that holds its
           patches, the middle of their area, and the cone of their normals
  seen     how much area each patch of a cluster shows in a direction to somebody outside of the cluster's ball. Not all that faces him is seen: the inner side of a chair's shell faces the room through
           the outer one, the inside of a cup through its wall. Such patches hold another light than those that are seen (mostly less, some much more). Taken by their cosines alone they falsify what
           the cluster sends: the light of the state came out 9 % too low (Dining Room, WL154), with what each patch shows it is within 0.7 %. Found once, by rays against the surface's own mesh,
           from the 4 x 4 cells of each patch in the directions of a map of T x T texels

A row is a patch as a member of a node: a patch has one for itself and one for every cluster above it. The rows of a node lie side by side.
"""

import math
from pathlib import Path

import numpy as np
import torch

from ..physical.cuda_kernel import Program, on_host, upload
from ..physical.ray_kernel import ray_kernel
from ..physical.shapes import mesh_frame
from .links import DT, Elements, rest_frames, rest_poses

CELLS = 16                              # clusters.cuh
LIFT = 1e-4                             # how far from the surface a ray starts
RAYS = 1 << 25                          # rays of one launch, at most (the display waits for it)


def patch_cells(car):
    """The 4 x 4 cells of every patch in the rest frames of the surfaces: (the middle of each cell, the normal and the tangent there [NP, 16, 9], the cells' shares of the patch's area [NP, 16],
    the patches' corners and the points between them on a grid of 5 x 5 [NP, 25, 3]), float64."""
    P, dev = int(car.NP), car.device
    p = torch.arange(P, device=dev)

    def at(places):
        n = len(places)
        u, v = places.repeat_interleave(n).repeat(P), places.repeat(n).repeat(P)
        return [x.view(P, n * n, 3) for x in rest_frames(car, p.repeat_interleave(n * n), u, v)]
    middles = (torch.arange(4, dtype=DT, device=dev) + .5) / 4
    share = (Elements._profiles(car, 2)[2][:, :, None] / 4).expand(P, 4, 4).reshape(P, CELLS)
    return torch.cat(at(middles), 2), share, at(torch.arange(5, dtype=DT, device=dev) / 4)[0]


class Tree:
    """Binary trees over patches, surface by surface, on the host: child [N, 2] (-1: a patch), begin and size [N] of the rows, patch [rows], the ball [N, 4], spread [N], roots (one for each surface that has
    patches), radius [NP]. The patches are the nodes 0 .. NP - 1."""

    def __init__(self, middle, reach, surface):
        P = len(middle)
        child, members = [(-1, -1)] * P, [np.array([p]) for p in range(P)]
        ball, spread = [np.append(middle[p], reach[p]) for p in range(P)], [0.] * P

        def node(ids):
            if len(ids) == 1:
                return int(ids[0])
            at = np.argmax(middle[ids].max(0) - middle[ids].min(0))
            ids = ids[np.argsort(middle[ids, at], kind="stable")]
            parts = node(ids[:len(ids) // 2]), node(ids[len(ids) // 2:])
            of = np.concatenate([members[k] for k in parts])
            centre = ((middle[of] - reach[of, None]).min(0) + (middle[of] + reach[of, None]).max(0)) / 2
            away = np.linalg.norm(middle[of] - centre, axis=1)
            child.append(parts), members.append(of), ball.append(np.append(centre, (away + reach[of]).max())), spread.append(away.max())
            return len(child) - 1
        self.roots = np.array([node(np.flatnonzero(surface == s)) for s in np.unique(surface)])
        self.child, self.ball, self.spread = np.array(child, np.int32), np.array(ball), np.array(spread)
        self.size = np.array([len(m) for m in members], np.int32)
        self.begin = np.concatenate(([0], np.cumsum(self.size)[:-1])).astype(np.int32)
        self.patch = np.concatenate(members).astype(np.int32)


class Clusters:
    """The clusters of a carrier's patches and their tables (see the module text). directions: texels along an edge of the map of directions.
    given_to(program): the kernels' Clusters for a program whose source includes clusters.cuh, at the poses of the last follow()."""

    def __init__(self, carrier, directions=16):
        car = self.car = carrier
        self.P, self.T, dev = int(car.NP), int(directions), car.device
        cells, share, grid = patch_cells(car)
        area = car.patch_area.to(DT)
        middle = (cells[:, :, :3] * share[:, :, None]).sum(1) / share.sum(1, keepdim=True)
        reach = 1.02 * (torch.cat((grid, cells[:, :, :3]), 1) - middle[:, None]).norm(dim=2).amax(1)                    # (the surface can leave the hull of these points a little)
        self.surface_of_patch = on_host(car.patch_surface)
        T = self.tree = Tree(on_host(middle), on_host(reach), self.surface_of_patch)
        self.N, self.rows = len(T.size), len(T.patch)
        self.surface = self.surface_of_patch[T.patch[T.begin]]
        # sums over the patches of every node, on the host: always in the same order, so that a second start finds the same numbers to the last bit
        node = np.repeat(np.arange(self.N), T.size)
        add = lambda x: np.add.reduceat(x[T.patch], T.begin)
        areas, normals = area.cpu().numpy(), (cells[:, :, 3:6] * share[:, :, None]).sum(1).cpu().numpy()
        axis = add(normals * areas[:, None])
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
        self.patch_of_row, row = upload(T.patch, torch.long), upload(node, torch.long)
        away = (cells[self.patch_of_row][:, :, 3:6] * upload(axis, DT)[row][:, None]).sum(2).amin(1).cpu().numpy()
        ball = upload(T.ball, DT)
        self.section = upload(np.where(np.arange(self.N) < self.P, add(areas), math.pi * T.ball[:, 3] ** 2), DT)
        widest = upload(np.maximum.reduceat(areas[T.patch], T.begin), DT)
        middles = add(on_host(middle) * areas[:, None]) / add(areas)[:, None]
        self.rest = dict(ball=ball, middle=upload(middles, DT), axis=upload(np.concatenate((axis, np.minimum.reduceat(away, T.begin)[:, None]), 1), DT), cell=cells)
        real, index = lambda x: x.to(torch.float32).contiguous(), lambda x: upload(x, torch.int32)
        self.program = Program(Path(__file__).with_suffix(".cu"))
        still = torch.eye(3, device=dev).repeat(len(car.specs), 1, 1)
        self._fixed = dict(P=self.P, N=self.N, T=self.T, surface=index(self.surface), child=index(T.child), begin=index(T.begin), size=index(T.size), patch=index(T.patch),
                           section=real(self.section), widest=real(widest), spread=upload(T.spread, torch.float32), share=real(share), area=real(area))
        at_rest = dict({k: real(v) for k, v in self.rest.items()}, turn=still.contiguous())
        self._given = {}
        self.given = self.program.struct("Clusters", **self._fixed, **at_rest, seen=None, cells=None, shows=None, bins=None)
        self._made(index(node))
        self._tables = dict(seen=self.seen, cells=self.cells, shows=self.shows, bins=self.bins)

    def _made(self, row_node):
        """The tables ``cells``, ``seen``, ``shows`` and ``bins`` (clusters.cuh)."""
        car, D, dev = self.car, self.T ** 2, self.car.device
        kinds = [s.kind for s in car.specs]
        into, meshes = torch.eye(4, dtype=DT).repeat(len(kinds), 1, 1), [0] * len(kinds)
        for i, kind in enumerate(kinds):
            if kind == "mesh":
                frame, mesh = mesh_frame(car, i)
                into[i], meshes[i] = frame @ car._charts[i][1].cpu(), mesh.handle
        kernel = ray_kernel(self.program, "show") if any(meshes) else self.program.show
        self.cells = torch.empty(self.rows * D, dtype=torch.int16, device=dev)          # (sixteen bits each)
        lanes, meshes, into = RAYS // CELLS, upload(meshes, torch.int64), upload(into[:, :3], torch.float32)
        for first in range(0, self.rows * D, lanes):
            kernel(min(self.rows * D - first, lanes), self.given, row_node, meshes, into, LIFT, first, self.cells)
        self.given.set(cells=self.cells)
        self.seen = torch.empty(self.rows * D, dtype=torch.float32, device=dev)
        self.program.areas(self.rows * D, self.given, row_node, self.seen)
        self.given.set(seen=self.seen)
        self.shows = torch.empty((self.N, D), dtype=torch.float32, device=dev)
        self.program.sums(self.N * D, self.given, self.shows)
        self.bins = torch.empty((self.P, D), dtype=torch.int32, device=dev)
        if car.NB > 256:
            raise ValueError("the clusters keep the direction bins of a patch in eight bits")
        self.program.places(self.P * D, self.given, car.nz, car.nphi, self.bins)
        self.given.set(shows=self.shows)

    def follow(self):
        """Brings the balls, middles, axes and cells to the carrier's present poses, in their places. What an update finds is what a new start finds: the numbers are made from the rest frames in double precision."""
        car, new = self.car, lambda *size: torch.empty(size, dtype=torch.float32, device=self.car.device)
        if getattr(self, "_revision", None) == car.pose_revision:
            return self
        self._revision, pose = car.pose_revision, rest_poses(car).contiguous()
        if not hasattr(self, "_nodes"):
            r = self.rest
            self._nodes, self._cells = torch.cat((r["ball"], r["middle"], r["axis"]), 1).contiguous(), r["cell"].contiguous()
            self._node_surface = self._fixed["surface"]
            self.ball, self.middle, self.axis, self.cell = new(self.N, 4), new(self.N, 3), new(self.N, 4), new(self.P, CELLS, 9)
        self.program.stand_nodes(self.N, pose, self._node_surface, self._nodes, self.ball, self.middle, self.axis)
        self.program.stand_cells(self.P * CELLS, pose, self._node_surface, self._cells, self.cell)          # (the first P nodes are the patches)
        self.turn = pose[:, :3, :3].mT.to(torch.float32).contiguous()
        for given in self._given.values():
            given.set(turn=self.turn)
        return self

    def given_to(self, program):
        """The kernels' Clusters for a program that includes clusters.cuh; follow() keeps it at the present poses."""
        self.follow()
        if program not in self._given:
            self._given[program] = program.struct("Clusters", **self._fixed, **self._tables, ball=self.ball, middle=self.middle, axis=self.axis, cell=self.cell, turn=self.turn)
        return self._given[program]

    def by_rows(self, table):
        """[rows, T T]: a table of rows and texels (``seen``, ``cells``), which lies node by node and texel by texel (clusters.cuh, row_at), row by row."""
        T, D = self.tree, self.T ** 2
        node = np.repeat(np.arange(self.N), T.size)
        at = T.begin[node].astype(np.int64) * D + np.arange(self.rows) - T.begin[node]
        return table[upload(at, torch.long)[:, None] + torch.arange(D, device=table.device)[None] * upload(T.size[node], torch.long)[:, None]]
