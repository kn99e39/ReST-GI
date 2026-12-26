"""The shapes of a scene for kernels (shapes.cuh): surfaces of a carrier and others, each in its own frame, at the carrier's present poses.

In its frame a shape is the unit sphere, the box [-1, 1]^3, the rectangle [-1, 1]^2 at z = 0, or a mesh inside [-1, 1]^3. The frame stands
still on the shape, so an edit changes the matrices that lead there and nothing else. The triangles of a mesh go to the ray tracing units
once (ray_kernel.Mesh) and are kept with the carrier. All meshes together are one thing that a ray asks in the world (ray_kernel.Group),
however many they are; it is made anew when one of them has moved.

What an edit leaves as it was. Surfaces and shapes that have made the same rigid motion since the last update are one body; those that have not
moved are one as well, body 0. What was found between the members of a body still holds, unless a shape of another body stood in the way or
stands there now. So whoever keeps such a finding asks for the shapes of other bodies alone, where they stood to the body and where they
stand (``Moves``).
"""

import torch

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
    same of every shape (-1 for one that is no surface and has been placed anew); given: the kernels' Moves for ``program``."""

    def __init__(self, program, bodies, by, before):
        ints = lambda x: upload(x, torch.int32) if x else None
        self.bodies, self.by, self.body = bodies, by, ints(bodies)
        self.given = program.struct("Moves", body=self.body, by=ints(by), before=before)

    def __bool__(self):
        return any(self.bodies) or any(self.by)


class Shapes:
    """shapes: (kind, number of the carrier's surface), or (kind, -1 - k) for the k-th of ``fixed``, which are the matrices from the world to
    the frames of shapes outside the carrier. given: the kernels' Shapes for ``program``."""

    def __init__(self, program, carrier, shapes, fixed=()):
        self.program, self.car, self.shapes = program, carrier, list(shapes)
        self.dtype = torch.float64 if program.real == "double" else torch.float32
        self.fixed = [torch.as_tensor(m, dtype=DT).cpu() for m in fixed]
        frames = {b: mesh_frame(carrier, i) for b, (kind, i) in enumerate(self.shapes) if kind == "mesh"}
        self.meshes, self._meshed = Group(mesh for _, mesh in frames.values()) if frames else None, list(frames)
        self._onto = [frames[b][0] if b in frames else None for b in range(len(self.shapes))]
        self.into = torch.empty((len(self.shapes), 3, 4), dtype=DT)
        ints = lambda x: upload(x, torch.int32) if x else None
        self.given = program.struct("Shapes", count=len(self.shapes), kind=ints([KINDS.index(kind) for kind, _ in self.shapes]), surface=ints([i for _, i in self.shapes]),
                                    into=None, meshes=0)
        self._world, self._placed = None, set()

    def place(self, k, to_frame):
        """Another matrix for the k-th shape of ``fixed``; the next follow() applies it."""
        self.fixed[k] = torch.as_tensor(to_frame, dtype=DT).cpu()
        self._placed.add(k)

    def follow(self):
        """Brings the matrices to the present poses. Returns the Moves since the last call, None at the first one."""
        car, first = self.car, self._world is None
        bodies, back = [0] * len(car.specs), [torch.eye(4, dtype=DT)]                   # back: what undoes the motion of a body
        for s, ((old, _), (new, inverse)) in enumerate(zip(car.world if first else self._world, car.world)):
            if old is not new and not torch.equal(old, new):
                undo = old @ inverse
                bodies[s] = next((k for k, m in enumerate(back) if k and torch.allclose(m, undo, rtol=0., atol=1e-9)), len(back))
                if bodies[s] == len(back):
                    back.append(undo)
        by = [bodies[i] if i >= 0 else -(-1 - i in self._placed) for _, i in self.shapes]
        before, self._world, self._placed = self.into.clone(), list(car.world), set()
        for b, (_, i) in enumerate(self.shapes):
            if first or by[b]:
                m = self.fixed[-1 - i] if i < 0 else car.world[i][1]
                self.into[b] = (m if self._onto[b] is None else self._onto[b] @ m)[:3]
        if first or any(by):
            self.given.set(into=upload(self.into, self.dtype))
        if first and self.meshes or any(by[b] for b in self._meshed):
            square = torch.eye(4, dtype=DT).repeat(len(self._meshed), 1, 1)
            square[:, :3] = self.into[self._meshed]
            self.meshes.place(torch.linalg.inv(square)[:, :3])
            self.given.set(meshes=self.meshes.handle)
        return None if first else Moves(self.program, bodies, by, upload(before[None] @ torch.stack(back)[:, None], self.dtype))
