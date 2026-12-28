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

Which factors no longer hold is known on the device. The host does not wait for it: the patches are sorted, those whose factors are gone first, and as many are made again as the builds
before had to (LANES: their number goes up and down with the motion; what is made for a patch whose factors hold is thrown away). ``settle`` waits for how many there were, and says whether they were all made. follow() asks it itself, but for a
caller that said wait=False and asks when its composition is on its way (coflo.rendering.first_hit).
"""

from pathlib import Path

import torch
import torch.nn.functional as Fn

from ..physical.cuda_kernel import Program, Told
from .generator import GlobalGenerator
from .split_states import INCIDENT, Modes, SplitField

AXES = slice(3, 9)                  # of a patch's features: its normal and its tangent (PatchGeometry)


LANES = 32                          # follow() has lanes for an eighth more patches than the last one needed, and for no fewer than the one before had, less a share of 1 / LANES
_LEFT = object()                    # KeptFactors.geometry where some factors do not hold at any


def _put(rows, at, values, new):
    """rows[at] = values, for those that are new ([len(at)] bool; None: for all). at: no row twice."""
    rows[at] = values if new is None else torch.where(new.view(-1, *[1] * (values.dim() - 1)), values, rows[at])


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

    def __init__(self, model, states, tolerance=.1, chunk=256, wait=True):
        if not keeps_factors(model):
            raise ValueError("the factors of this generator are not functions of a token and the bin directions")
        self.model, self.states, self.split, self.tolerance, self.chunk = model, states, states.split, float(tolerance), int(chunk)
        car, new = states.carrier, lambda *shape: torch.zeros(shape, dtype=torch.float32, device=states.carrier.device)
        self.P, self.NB, self.K, self.R = int(car.NP), int(car.NB), model.K, model.R_out
        self.token, self.axes = new(self.P, model.config["token"]), new(self.P, 6)                 # what c and a of a patch were made from
        self.c = new(self.P, self.NB, 3, self.K, 5)
        self.Q, self.receive = new(self.P, 3, model.RHO, self.K), new(self.P, 3, self.K, model.RHO)
        self.flat = new(len(self.split.flat_patches), 3, self.R, self.K)                             # a, summed over the bins; both without the generator's output scale, which the latent takes (incident)
        self.directed = torch.cat((self.split.full_patches, self.split.lobed_patches))
        self.full = new(len(self.directed), self.NB, 3, self.R, self.K)                              # a on these
        self.modes = Modes(self.split, model)
        self.change = new(self.P)                               # how far every patch is from where its c and a were made (see follow)
        self.wait, self.geometry, self._asked, self._many, self._sent = bool(wait), None, None, (0, 0), None               # _many: how many flat and other patches the last follow() found without their factors
        self.program = Program(Path(__file__).with_suffix(".cu"))
        self._answer, self._lanes = None, (0, 0)
        self._sets = torch.zeros(self.P, dtype=torch.uint8, device=car.device)                      # of every patch in the order of ``_all``: 0: a flat one, 2: another
        self._all = torch.cat((self.split.flat_patches, self.directed))
        self._sets[len(self.split.flat_patches):] = 2

    # ------------------------------------------------------------------------------------------------ the factors
    @torch.no_grad()
    def ahead(self, geometry):
        """Asks the device which factors hold at this geometry, for a follow() that comes later. Nothing of the factors changes here."""
        if geometry is self.geometry or (self._asked is not None and self._asked["geometry"] is geometry):
            return self
        token, axes = self.model.tokens(geometry), geometry.x[:, AXES]
        asked = self._asked = dict(geometry=geometry, token=token, axes=axes, change=None, hold=None)
        if self.geometry is not None:
            change = torch.linalg.vector_norm(token - self.token, dim=1) / torch.linalg.vector_norm(self.token, dim=1)
            turn = torch.linalg.vector_norm((axes - self.axes).view(self.P, 2, 3), dim=2).amax(1)
            change = torch.maximum(change, turn)
            hold = asked["hold"] = change <= self.tolerance
            asked["change"] = torch.where(hold, change, torch.zeros_like(change))
        return self

    @torch.no_grad()
    def follow(self, geometry):
        """Brings the factors to this geometry (PatchGeometry): makes those again that do not hold there. Without ``wait`` as many as there are lanes for, and settle() has to be asked."""
        if geometry is self.geometry:
            if self._sent is None:
                self._many = 0, 0
            return self
        self._follow(geometry)
        while self.wait and not self.settle():
            self._follow(geometry)
        return self

    def _follow(self, geometry):
        self.settle()                                                                               # (of the one before: how many lanes this one gets)
        self.ahead(geometry)
        asked, self._asked = self._asked, None
        m, token = self.model, asked["token"]
        self.Q = Fn.softplus(m.head_Q(token)).view(self.P, 3, m.RHO, self.K)
        self.receive = Fn.softplus(m.head_P(token)).view(self.P, 3, self.K, m.RHO)
        flat, first, rest = len(self.split.flat_patches), self.geometry is None, self.geometry is _LEFT      # (rest: those that the follow() before had no lanes for)
        self.geometry = geometry
        if first:
            self._renew(asked, None, (flat, self.P - flat))
            self._many, self._lanes = (flat, self.P - flat), (flat // 16, (self.P - flat) // 4)      # (a first guess; settle() corrects it)
            return
        self.change = asked["change"]
        gone = ~asked["hold"][self._all]
        many = torch.stack((gone[:flat].sum(), gone[flat:].sum()))
        order = torch.argsort(self._sets + (~gone).to(torch.uint8), stable=True)                    # the flat ones without factors, the other flat ones, the others in the same way
        lanes = tuple(min(n, k) for n, k in zip((flat, self.P - flat), self._lanes))
        self._renew(asked, (order, gone), lanes)
        self._answer = Told(many.to(torch.int32), self._answer)
        self._sent = lanes, rest

    def _renew(self, asked, which, lanes):
        """Makes c and a of so many flat and other patches again. which: None (of all), or (their order, those without factors first; whether one has none, in the order of ``_all``): the others of these
        patches keep what they have."""
        token, axes, geometry, flat = asked["token"], asked["axes"], self.geometry, len(self.split.flat_patches)
        zero = getattr(self.model, "zero_patches", None)
        made = []
        for begin, n, of in ((0, lanes[0], self.flat), (flat, lanes[1], self.full)):
            for first in range(begin, begin + n, self.chunk):
                at = slice(first, min(first + self.chunk, begin + n))
                at = torch.arange(at.start, at.stop, device=token.device) if which is None else which[0][at]
                patches, new = self._all[at], None if which is None else which[1][at]
                a = self._make(token, geometry, patches, new)
                if zero is not None:
                    a = a * (~zero[patches]).to(a.dtype).view(-1, 1, 1, 1, 1)
                _put(of, at - begin, a.sum(1) if of is self.flat else a, new)
                made.append((patches, new))
        if which is None:
            self.token[:], self.axes[:] = token, axes
        elif made:
            patches, new = (torch.cat(x) for x in zip(*made))
            _put(self.token, patches, token[patches], new)
            _put(self.axes, patches, axes[patches], new)

    def _make(self, token, geometry, patches, new):
        """Makes c of these patches again (of those that are ``new``; None: of all) and returns their a [n, NB, 3, R, K]."""
        m, n = self.model, len(patches)
        tb = m._tb(token, geometry, patches)
        _put(self.c, patches, Fn.softplus(m.head_c(tb)).view(n, self.NB, 3, self.K, 5), new)
        return Fn.softplus(m.head_a(tb)).view(n, self.NB, 3, self.R, self.K)

    def settle(self):
        """Waits until the device has come to the end of the last follow(). Returns whether it made all factors again that did not hold; if not, those that are left are made by the next one, which then takes
        the geometry for another one."""
        if self._sent is None:
            return True
        (lanes, rest), self._sent = self._sent, None
        many = tuple(self._answer.numbers().tolist())
        if not rest:
            self._many, self._lanes = many, tuple(max(k + k // 8 + 16, n - n // LANES) for k, n in zip(many, self._lanes))
        if all(k <= n for k, n in zip(many, lanes)):
            return True
        self.geometry = _LEFT
        return False

    @property
    def renewed(self):
        """How many patches had c and a made again by the last follow()."""
        self.settle()
        return sum(self._many)

    def report(self):
        """What the last follow() did: patches, how many of them had c and a made again, and how far the patches are now from where those in use were
        made (the relative distance of the tokens, or the turn in radians, whichever is larger): the largest and the mean over the patches. Reading
        that waits for the device."""
        return dict(patches=self.P, renewed=self.renewed, largest_change=float(self.change.max()), mean_change=float(self.change.mean()))

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in (self.token, self.axes, self.c, self.Q, self.receive, self.flat, self.full))

    # ------------------------------------------------------------------------------------------------ the state
    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        """The learned incident Global state E at this geometry for a split source state with moments. into: an incident state to add it to, in place of a new one."""
        self.follow(geometry)
        moments = source.moments.view(self.P, self.NB, 5, 3).to(torch.float32).contiguous()
        if moments.is_cuda:
            u, lit = torch.empty((self.P, 3, self.K, 1), dtype=torch.float32, device=moments.device), torch.empty((self.P, -(-self.NB // 32)), dtype=torch.int32, device=moments.device)
            self.program.lit_bins(lit.numel(), moments, self.NB, lit)
            self.program.taken_in(u.numel(), self.c, moments, lit, self.K, self.NB, u)
        else:
            u = torch.einsum("pbckr,pbrc->pck", self.c, moments)[..., None]                         # [P, 3, K, 1]
        g = torch.matmul(self.Q, u).sum(0, keepdim=True)                                            # [1, 3, RHO, 1]
        z = torch.matmul(self.receive, g * torch.exp(self.model.log_scale))                         # [P, 3, K, 1]
        E, add = SplitField.unset(self.split, INCIDENT) if into is None else into, into is not None
        self.modes.flat(E, slice(None), torch.matmul(self.flat, z[self.split.flat_patches])[..., 0], add)
        self.modes.directed(E, torch.matmul(self.full, z[self.directed][:, None])[..., 0], add=add) # [n, NB, 3, R]
        return E
