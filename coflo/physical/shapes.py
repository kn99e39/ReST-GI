"""The shapes of a scene for kernels (shapes.cuh): surfaces of a carrier and others, each in its own frame, at the carrier's present poses.

In its frame a shape is the unit sphere, the box [-1, 1]^3, the rectangle [-1, 1]^2 at z = 0, or a mesh inside [-1, 1]^3. The frame stands
still on the shape, so an edit changes the matrices that lead there and nothing else. The triangles of a mesh go to the ray tracing units
once (ray_kernel.Mesh) and are kept with the carrier. All meshes together are one thing that a ray asks in the world (ray_kernel.Group),
however many they are; it is made anew when one of them has moved, once for all who ask the same meshes of a carrier (the link relation
and the exposure do). Each of them keeps the one it was given at its last ``follow`` until the next: what has not followed an edit asks
the meshes where they stood, as its matrices do.

What an edit leaves as it was. Surfaces and shapes that have made the same rigid motion since the last update are one body; those that have not
moved are one as well, body 0. What was found between the members of a body still holds, unless a shape of another body stood in the way or
stands there now. So whoever keeps such a finding asks for the shapes of other bodies alone, where they stood to the body and where they
stand (``Moves``). Most of a scene stands as a rule, and what is found between surfaces that stand is most of what there is to keep: for that
body the shapes of the others are held by boxes in the world, and those that are meshes are one thing for a ray as they stand and another as
they stood (``Shapes.moved``).
"""

from types import SimpleNamespace

import numpy as np
import torch

from ..geometry.affine import inverse
from .cuda_kernel import upload
from .ray_kernel import Group, Mesh

DT = torch.float64
KINDS = ("sphere", "box", "rect", "mesh")           # as in shapes.cuh


def mesh_frame(carrier, i):
    """(the matrix from the object space of the carrier's mesh surface i to its frame, its Mesh)."""
    kept = carrier.__dict__.setdefault("_mesh_frames", {})
    if i not in kept:
        mesh, rest = carrier.specs[i].mesh, torch.linalg.inv(carrier._charts[i][1].cpu())
        x = torch.as_tensor(mesh.vertices, dtype=DT) @ rest[:3, :3].T + rest[:3, 3]
        low, high = x.amin(0), x.amax(0)
        half = (high - low) / 2 * 1.02 + 1e-4
        frame = torch.eye(4, dtype=DT)
        frame[:3] = torch.cat((torch.diag(1 / half), (-(low + high) / 2 / half)[:, None]), 1)
        corners = (x @ frame[:3, :3].T + frame[:3, 3])[torch.as_tensor(mesh.faces, dtype=torch.long)]
        kept[i] = frame @ rest, Mesh(corners.to(carrier.device))
    return kept[i]


class Moves:
    """What has moved between two updates. bodies: of every surface of the carrier the number of its body (``body``: on the device); by: the
    same of every shape (-1 for one that is no surface and has been placed anew); was: the shapes' matrices before, on the host; given: the
    kernels' Moves for ``program``."""

    def __init__(self, program, bodies, by, before, was):
        ints = lambda x: upload(x, torch.int32) if x else None
        self.bodies, self.by, self.body, self.was = bodies, by, ints(bodies), was
        self.given = program.struct("Moves", body=self.body, by=ints(by), before=before)

    def __bool__(self):
        return any(self.bodies) or any(self.by)


class Shapes:
    """shapes: (kind, number of the carrier's surface), or (kind, -1 - k) for the k-th of ``fixed``, which are the matrices from the world to
    the frames of shapes outside the carrier (a mesh among these is its box: its triangles are those of ``others``). given: the kernels' Shapes for ``program``."""

    def __init__(self, program, carrier, shapes, fixed=()):
        self.program, self.car, self.shapes = program, carrier, list(shapes)
        self.dtype = torch.float64 if program.real == "double" else torch.float32
        self.fixed = [torch.as_tensor(m, dtype=DT).cpu() for m in fixed]
        frames = {b: mesh_frame(carrier, i) for b, (kind, i) in enumerate(self.shapes) if kind == "mesh" and i >= 0}
        self._meshed = list(frames)
        self.meshes = _group(carrier, [i for kind, i in self.shapes if kind == "mesh" and i >= 0], [mesh for _, mesh in frames.values()]) if frames else None
        self._onto = [frames[b][0] if b in frames else None for b in range(len(self.shapes))]
        self.into = torch.empty((len(self.shapes), 3, 4), dtype=DT)
        ints = lambda x: upload(x, torch.int32) if x else None
        self.given = program.struct("Shapes", count=len(self.shapes), kind=ints([KINDS.index(kind) for kind, _ in self.shapes]), surface=ints([i for _, i in self.shapes]),
                                    into=None, meshes=0)
        self._frames = None
        self._world, self._placed, self._held = None, set(), (0, None)                  # _held: the meshes as this one asks them, and what keeps them there
        self.others = None                      # a function that gives the handle of other structures that hold the same meshes, where they stand now (KernelScene.handle), or None: they need not be placed here

    def place(self, k, to_frame):
        """Another matrix for the k-th shape of ``fixed``; the next follow() applies it."""
        self.fixed[k] = torch.as_tensor(to_frame, dtype=DT).cpu()
        self._placed.add(k)

    def follow(self):
        """Brings the matrices to the present poses. Returns the Moves since the last call, None at the first one."""
        car, first = self.car, self._world is None
        bodies, back = np.zeros(len(car.specs), dtype=np.int64), [np.eye(4)]             # back: what undoes the motion of a body
        other = [] if first else [s for s, ((old, _), (new, _)) in enumerate(zip(self._world, car.world)) if old is not new]
        if other:
            old, new, inverse = (np.stack([m.numpy() for m in some]) for some in ([self._world[s][0] for s in other], [car.world[s][0] for s in other], [car.world[s][1] for s in other]))
            moved = (old != new).any((1, 2))
            left, undo = np.array(other)[moved], old[moved] @ inverse[moved]
            while len(left):                                                             # those that move like the first of them, together
                same = np.abs(undo - undo[0]).max((1, 2)) <= 1e-9
                bodies[left[same]] = len(back)
                back.append(undo[0])
                left, undo = left[~same], undo[~same]
        bodies = bodies.tolist()
        by = [bodies[i] if i >= 0 else -(-1 - i in self._placed) for _, i in self.shapes]
        before, self._world, self._placed = self.into.clone(), list(car.world), set()
        some = [b for b in range(len(self.shapes)) if first or by[b]]
        if some:
            if self._frames is None:
                self._frames = np.stack([np.eye(4) if m is None else m.numpy() for m in self._onto])
            m = np.stack([(self.fixed[-1 - i] if i < 0 else car.world[i][1]).numpy() for i in (self.shapes[b][1] for b in some)])
            self.into.numpy()[some] = (self._frames[some] @ m)[:, :3]
        if first or any(by):
            self.given.set(into=upload(self.into, self.dtype))
        if self.meshes is not None and self.others is not None:
            self._held = self.others(), None
            self.given.set(meshes=self._held[0])
        elif self.meshes is not None and (first or any(by[b] for b in self._meshed) or self.meshes.handle != self._held[0]):
            world = _to_world(self.into[self._meshed])
            if self.meshes.placed is None or not torch.equal(self.meshes.placed, world):        # (else another one who asks the same meshes has placed them)
                self.meshes.place(world)
                self.meshes.placed = world
            self._held = self.meshes.handle, self.meshes.memory
            self.given.set(meshes=self._held[0])
        return None if first else Moves(self.program, bodies, by, upload(before[None] @ torch.from_numpy(np.stack(back))[:, None], self.dtype), before)

    def largest(self):
        """The numbers of the shapes that are meshes, those with the largest boxes first (a rigid motion leaves a box as large as it was)."""
        if not self._meshed:
            return []
        size = _to_world(self.into[self._meshed])[:, :, :3].norm(dim=1).prod(1)
        return [self._meshed[j] for j in torch.argsort(size, descending=True, stable=True).tolist()]

    def moved(self, moves, margin=1e-4):
        """The shapes that are not of the body that stands (they have moved, or were placed anew), for whoever keeps what was found between surfaces that
        stand: count; forms: whether one of them is of closed form; reach [count, 6] (on the host): a box in the world, least and largest, around each one as it
        stood and as it stands, larger by ``margin`` of its size; now, before: those that are meshes as one thing for a ray in the world, as they stand and as
        they stood (ray_kernel.Group; 0: none of them is a mesh). The two hold until the next call."""
        rows = [b for b, by in enumerate(moves.by) if by]
        out = SimpleNamespace(count=len(rows), forms=any(self.shapes[b][0] != "mesh" for b in rows), reach=torch.zeros((0, 6), dtype=DT), now=0, before=0)
        self._moved = None
        if not rows:
            return out
        whole = torch.tensor([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)], dtype=DT)
        flat = torch.tensor([[1., 1., 0. if self.shapes[b][0] == "rect" else 1.] for b in rows], dtype=DT)
        matrices = [_to_world(m[rows]) for m in (moves.was, self.into)]
        corners = torch.cat([(whole[None] * flat[:, None]) @ m[:, :, :3].mT + m[:, None, :, 3] for m in matrices], 1)       # [rows, 16, 3]
        low, high = corners.amin(1), corners.amax(1)
        more = margin * (high - low).amax(1, keepdim=True) + 1e-6
        out.reach = torch.cat((low - more, high + more), 1)
        meshes = [j for j, b in enumerate(self._meshed) if moves.by[b]]
        if meshes:
            at = [rows.index(self._meshed[j]) for j in meshes]
            self._moved = [Group(self.meshes.meshes[j] for j in meshes) for _ in matrices]
            for group, m in zip(self._moved, matrices):
                group.place(m[at])
            out.before, out.now = (group.handle for group in self._moved)
        return out


def _group(carrier, surfaces, meshes):
    """The meshes of these surfaces of a carrier as one thing for a ray (ray_kernel.Group), one for all who ask the same ones; ``placed``: the matrices
    by which it was placed last."""
    kept = carrier.__dict__.setdefault("_mesh_groups", {})
    if tuple(surfaces) not in kept:
        kept[tuple(surfaces)] = group = Group(meshes)
        group.placed = None
    return kept[tuple(surfaces)]


def _to_world(into):
    """[n, 3, 4]: the matrices from the frames of shapes to the world, from those that lead into the frames."""
    square = torch.eye(4, dtype=DT).repeat(len(into), 1, 1)
    square[:, :3] = into
    return torch.from_numpy(inverse(square.numpy()))[:, :3]
