"""Light that arrives on the lobed patches of a split state in rays one by one.

A patch that keeps the direction of its light takes 1.8 MB for it by direction (coflo.transport.split_states, Landing), and what has landed there is brought to the patch's numbers by a product with the
incident directions of its operator. That is the way for a patch on which tens of thousands of rays arrive. Where a build differs from what is kept by some rays a patch (a shape that moved takes them,
or gives them back), each of them goes to the numbers by itself: its flux times the operator's incident directions at the four direction nodes around it, onto the four spatial nodes around it.

    rays = Singles(room)
    program.some_kernel(.., rays.empty().given_to(program))         # a kernel of a source that includes single_rays.cuh: single(rays, patch, bin, u, v, zz, pp, sign, flux)
    rays.told()                                                     # their number sets out for the host
    rays.onto(field, rays.many())                                   # field (an incident split state) += their light
"""

import torch

from .lobes import Columns, Mirror


class Singles:
    def __init__(self, room):
        self.room, self._given = 0, {}
        self.tally = torch.zeros(1, dtype=torch.int32, device="cuda")
        self._pinned, self._there = torch.zeros(1, dtype=torch.int32).pin_memory(), None
        self.widen(room)

    def widen(self, room):
        """Room for that many; what is there is lost."""
        if room > self.room:
            new = lambda *size, dtype=torch.float32: torch.empty(size, dtype=dtype, device="cuda")
            self.room = int(room)
            self.held = dict(patch=new(self.room, dtype=torch.int32), bin=new(self.room, dtype=torch.int32), place=new(self.room, 4), flux=new(self.room, 3), tally=self.tally)
            self._given = {}
        return self

    def empty(self):
        self.tally.zero_()
        self._there = None
        return self

    def given_to(self, program):
        if program not in self._given:
            self._given[program] = program.struct("Singles", room=self.room, **self.held)
        return self._given[program]

    def told(self):
        """The number of the rays sets out for the host."""
        self._pinned.copy_(self.tally, non_blocking=True)
        self._there = torch.cuda.Event()
        self._there.record()
        return self

    def many(self):
        """How many rays were found: beyond ``room`` they are not here. Waits until the device has come to where ``told`` was called, not to what was sent after it."""
        if self._there is None:
            self.told()
        self._there.synchronize()
        return int(self._pinned[0])

    @staticmethod
    def serves(split):
        """Whether every part of this split state takes rays one by one."""
        return all(isinstance(part.op, (Columns, Mirror)) for part in split.parts)

    def onto(self, field, many):
        """field += the light of the first ``many`` rays (at most as many as there are) on the lobed patches."""
        split = field.split
        for part, z in zip(split.parts, field.held) if many else ():
            E, width = (None, 0) if isinstance(part.op, Mirror) else part.op.wide
            part.op.run.bring(many * (1 if E is None else part.op.numbers), self.given_to(part.op.run), split.slots, len(split.full_patches), part.place(len(split.lobed_patches)), E,
                              z.shape[1], width, *field.nodes, z)
        return field
