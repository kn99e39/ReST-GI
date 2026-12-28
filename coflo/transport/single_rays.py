"""Light that arrives on the lobed patches of a split state in rays one by one.

A patch that keeps the direction of its light takes 1.8 MB for it by direction (coflo.transport.split_states, Landing), and what has landed there is brought to the patch's numbers by a product with the
incident directions of its operator. That is the way for light that is gathered over many builds. The rays of one build go to the numbers by themselves: the flux of each times the operator's incident
directions at the four direction nodes around it, onto the four spatial nodes around it. Some hundreds of them each give what they bring to every number (kernel ``bring``). Many are sorted first by the cell
between four spatial nodes that they arrive in, and a lane adds up one number over the rays of one cell (``bring_many``): the 85,000 rays that light the 64 moving patches with direction of the Dining Room
took 0.9 ms by way of the state by direction (0.1 GB of it, a thirtieth of which was lit) and take 0.1 this way (WL152).

    rays = Singles(room)
    program.some_kernel(.., rays.empty().given_to(program))         # a kernel of a source that includes single_rays.cuh: single(rays, patch, bin, u, v, zz, pp, sign, flux)
    rays.told()                                                     # their number sets out for the host
    rays.onto(field, rays.many())                                   # field (an incident split state) += their light
"""

import torch

from ..physical.cuda_kernel import Told
from .lobes import Columns, Mirror


MANY = 1 << 12                          # rays from which on they are sorted


class Singles:
    def __init__(self, room):
        self.room, self._given = 0, {}
        self.tally = torch.zeros(1, dtype=torch.int32, device="cuda")
        self._told = self._memory = None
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
        self._told = None
        return self

    def given_to(self, program):
        if program not in self._given:
            self._given[program] = program.struct("Singles", room=self.room, **self.held)
        return self._given[program]

    def told(self):
        """The number of the rays sets out for the host."""
        self._told = self._memory = Told(self.tally, self._memory)
        return self

    def many(self):
        """How many rays were found: beyond ``room`` they are not here. Waits until the device has come to where ``told`` was called, not to what was sent after it."""
        if self._told is None:
            self.told()
        return int(self._told.numbers()[0])

    @staticmethod
    def serves(split):
        """Whether every part of this split state takes rays one by one."""
        return all(isinstance(part.op, (Columns, Mirror)) for part in split.parts)

    def onto(self, field, many):
        """field += the light of the first ``many`` rays (at most as many as there are) on the lobed patches."""
        split = field.split
        for part, z in zip(split.parts, field.held) if many else ():
            (E, width), run, (S, A) = (None, 0) if isinstance(part.op, Mirror) else part.op.wide, part.op.run, field.nodes
            where = self.given_to(run), split.slots, len(split.full_patches), part.place(len(split.lobed_patches))
            if E is None or many < MANY:
                run.bring(many * (1 if E is None else part.op.numbers), *where, E, z.shape[1], width, S, A, z)
                continue
            count = torch.zeros(len(part) * (S - 1) ** 2 + 1, dtype=torch.int32, device=z.device)
            run.count_cells(many, *where, S, count)
            first = torch.cumsum(count, 0, dtype=torch.int32) - count
            sorted_ = torch.empty((many, 8), dtype=torch.float32, device=z.device)
            run.sort_rays(many, *where, S, A, first.clone(), sorted_)
            run.bring_many((len(first) - 1) * width, first, sorted_, E, part.op.numbers, width, S, A, z)
        return field
