"""The factors of a Global generator, kept from one state build to the next: after an edit those are made again that no longer hold.

A Global generator (coflo.transport.generator) makes four factors per patch, from the geometry alone: c and Q take the light that the patch receives
from the sources into the common Global latent, P and a take the latent to the patch's incident Global state. They are functions of two things, the
patch's token and the world directions of its bins. The tokens carry the scene: rounds of messages, weighted with the form factors of the link
relation, and of means over all patches.

What an edit does to them. The form factors change of every patch that sees the moved object; the messages take that on to the patches these see, the
means to all patches at once. So after an edit of an object no token is exactly what it was, and none of the factors made from it. How much a token has
changed differs from patch to patch, and it is known: the tokens cost little beside the factors, which are made for every direction bin, so they are
computed anew after every change of the relation. That is how the influence of the changed links on each patch is found, by the generator's own rules
and without a guess at who is concerned. Then

  Q, P   one small matrix each per patch, are made anew for all patches. They cost next to nothing, and most of what kept factors are off by came from them
  c, a   made for every direction bin, are the costly ones. They are made again on the patches whose token is further than ``tolerance`` from the one
         they were made from (L2, relative), or that have turned by more than ``tolerance`` (radians), and kept elsewhere

A patch of the moved object is judged like any other. Its place is part of its token, so a small move leaves its factors as valid as the small change that
the same move causes on the patches around it; a turn shows in the token as well, and besides turns the directions of its bins.

The comparison is with the token of the making, not with the one of the build before: what a kept factor may be off by is bounded at every build and does
not add up over a sequence of edits. ``report`` says what was kept and how far the tokens of the kept factors have moved. Where nothing has moved the
geometry is the same object (LinkCoupling.patch_geometry), and all factors hold exactly: an edit of a light that hides nothing, a further round of a running
mean. tolerance=0 keeps a factor only while its inputs are the same to the last bit.

The incident Global state is put together from the factors, kept and new alike, at every build:

  u = c m(s),   g = sum over the patches of Q u,   z = P g,   E = modes (a z)

because the latent g joins every receiver with every sender: a change of the light on one patch reaches E everywhere. Of the factors a the flat patches of a
split state (coflo.transport.split_states) need the sum over the bins alone. On the others the modes are the direction nodes of a full patch, or what the numbers of
a lobed one make of them.

Which factors no longer hold is the one thing here that the host has to read from the device. A read in the middle of a build waits for everything that was sent before
it, and the device then has nothing to do while the host prepares what follows. So a build asks early (``ahead``): the tokens are made and the answer is sent to the
host's memory before the source state is on its way, and when the factors are wanted the host waits for that answer alone (Dining Room, with the same for the stamps
of the cover in coflo.transport.coupling_kernel: generator and coupling 62.0 -> 60.4 ms a frame, 21.9 -> 20.6 with the small patches flat; WL150B).
"""

import numpy as np
import torch
import torch.nn.functional as Fn

from ..physical.cuda_kernel import on_host, upload
from .generator import GlobalGenerator
from .split_states import INCIDENT, Modes, SplitField

AXES = slice(3, 9)                  # of a patch's features: its normal and its tangent (PatchGeometry)


def keeps_factors(model):
    """Whether KeptFactors can hold this generator's factors: the GlobalGenerator itself, or a wrapper that hands its parts on. Not where they are functions
    of more than the token and the directions of the bins: with ``sight``, what a patch sees in each bin changes also where its own token does not."""
    g = getattr(model, "_g", model)
    return isinstance(g, GlobalGenerator) and not getattr(g, "sight", 0)


class KeptFactors:
    """The factors of ``model`` on the patches of the split responses ``states`` (coflo.transport.split_states.SplitResponse). Stands for the
    generator in a composition: SplitResponse.global_incident asks it for the state.

    model.zero_patches: patches on which E is taken as zero, as in SplitResponse.global_incident."""

    start = "s"

    def __init__(self, model, states, tolerance=.1, chunk=256):
        if not keeps_factors(model):
            raise ValueError("the factors of this generator are not functions of a token and the bin directions")
        self.model, self.states, self.split, self.tolerance, self.chunk = model, states, states.split, float(tolerance), int(chunk)
        car, new = states.carrier, lambda *shape: torch.zeros(shape, dtype=torch.float32, device=states.carrier.device)
        self.P, self.NB, self.K, self.R = int(car.NP), int(car.NB), model.K, model.R_out
        self.token, self.axes = new(self.P, model.config["token"]), new(self.P, 6)                 # what c and a of a patch were made from
        self.c = new(self.P, 3, self.K, self.NB * 5)
        self.Q, self.receive = new(self.P, 3, model.RHO, self.K), new(self.P, 3, self.K, model.RHO)
        self.flat = new(len(self.split.flat_patches), 3, self.R, self.K)                             # a, summed over the bins
        self.directed = torch.cat((self.split.full_patches, self.split.lobed_patches))
        self.full = new(len(self.directed), self.NB, 3, self.R, self.K)                              # a on these
        self.modes = Modes(self.split, model)
        self.change = new(self.P)                               # how far every patch is from where its c and a were made (see follow)
        self.geometry, self.renewed, self._asked = None, None, None
        on_device = torch.device(car.device).type == "cuda"
        self._told = torch.empty(self.P, dtype=torch.bool).pin_memory() if on_device else None      # where the device writes which factors hold

    # ------------------------------------------------------------------------------------------------ the factors
    @torch.no_grad()
    def ahead(self, geometry):
        """Asks the device which factors hold at this geometry, for a follow() that comes when other work has been sent to the device: it then waits for this
        answer alone (see the module text). Nothing of the factors changes here."""
        if geometry is self.geometry or (self._asked is not None and self._asked["geometry"] is geometry):
            return self
        token, axes = self.model.tokens(geometry), geometry.x[:, AXES]
        asked = self._asked = dict(geometry=geometry, token=token, axes=axes, change=None, hold=None, there=None)
        if self.geometry is not None:
            change = torch.linalg.vector_norm(token - self.token, dim=1) / torch.linalg.vector_norm(self.token, dim=1)
            turn = torch.linalg.vector_norm((axes - self.axes).view(self.P, 2, 3), dim=2).amax(1)
            change = torch.maximum(change, turn)
            hold = asked["hold"] = change <= self.tolerance
            asked["change"] = torch.where(hold, change, torch.zeros_like(change))
            if self._told is not None and hold.is_cuda:
                self._told.copy_(hold, non_blocking=True)
                asked["there"] = torch.cuda.Event()
                asked["there"].record()
        return self

    @torch.no_grad()
    def follow(self, geometry):
        """Brings the factors to this geometry (PatchGeometry): makes those again that do not hold there."""
        if geometry is self.geometry:
            self.renewed = 0
            return self
        self.ahead(geometry)
        asked, self._asked = self._asked, None
        m, token, axes = self.model, asked["token"], asked["axes"]
        self.Q = Fn.softplus(m.head_Q(token)).view(self.P, 3, m.RHO, self.K)
        self.receive = Fn.softplus(m.head_P(token)).view(self.P, 3, self.K, m.RHO)
        if asked["hold"] is None:
            old = np.ones(self.P, dtype=bool)
        else:
            self.change = asked["change"]
            if asked["there"] is None:
                old = ~asked["hold"].cpu().numpy()
            else:
                asked["there"].synchronize()                                                        # (waits until the device has come to the answer, not for what was sent after it)
                old = ~self._told.numpy()
        self.geometry, self.renewed = geometry, int(old.sum())
        scale, zero = torch.exp(self.model.log_scale), getattr(self.model, "zero_patches", None)
        for whole, of in ((self.split.flat_patches, self.flat), (self.directed, self.full)):
            rows = np.flatnonzero(old[on_host(whole)])
            for first in range(0, len(rows), self.chunk):
                at = upload(rows[first:first + self.chunk], torch.long)
                a = self._make(token, geometry, whole[at]) * scale
                if zero is not None:
                    a = a * (~zero[whole[at]]).to(a.dtype).view(-1, 1, 1, 1, 1)
                of[at] = a.sum(1) if of is self.flat else a
        if self.renewed:
            at = slice(None) if self.renewed == self.P else upload(np.flatnonzero(old), torch.long)
            self.token[at], self.axes[at] = token[at], axes[at]
        return self

    def _make(self, token, geometry, patches):
        """Makes c of these patches again and returns their a [n, NB, 3, R, K]."""
        m, n = self.model, len(patches)
        tb = m._tb(token, geometry, patches)
        self.c[patches] = Fn.softplus(m.head_c(tb)).view(n, self.NB, 3, self.K, 5).permute(0, 2, 3, 1, 4).reshape(n, 3, self.K, -1)
        return Fn.softplus(m.head_a(tb)).view(n, self.NB, 3, self.R, self.K)

    def report(self):
        """What the last follow() did: patches, how many of them had c and a made again, and how far the patches are now from where those in use were
        made (the relative distance of the tokens, or the turn in radians, whichever is larger): the largest and the mean over the patches. Reading
        that waits for the device."""
        return dict(patches=self.P, renewed=self.renewed, largest_change=float(self.change.max()), mean_change=float(self.change.mean()))

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in (self.token, self.axes, self.c, self.Q, self.receive, self.flat, self.full))

    # ------------------------------------------------------------------------------------------------ the state
    @torch.no_grad()
    def incident(self, geometry, source):
        """The learned incident Global state E at this geometry for a split source state with moments."""
        self.follow(geometry)
        m = source.moments.view(self.P, self.NB, 5, 3).to(torch.float32).permute(0, 3, 1, 2).reshape(self.P, 3, -1, 1)
        u = torch.matmul(self.c, m)                                                                 # [P, 3, K, 1]
        g = torch.matmul(self.Q, u).sum(0, keepdim=True)                                            # [1, 3, RHO, 1]
        z = torch.matmul(self.receive, g)                                                           # [P, 3, K, 1]
        E = SplitField.unset(self.split, INCIDENT)
        self.modes.flat(E, slice(None), torch.matmul(self.flat, z[self.split.flat_patches])[..., 0])
        self.modes.directed(E, torch.matmul(self.full, z[self.directed][:, None])[..., 0])          # [n, NB, 3, R]
        return E
