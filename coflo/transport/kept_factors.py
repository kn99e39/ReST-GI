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

Which factors no longer hold is known on the device; how many there are, the host has to know before it can send off their making. ``ahead`` asks it as soon as the geometry is there: a composition does so first
of all (compose.coflo_total), and when it comes to the generator, half a frame later, the answer has arrived. So exactly the factors that do not hold are made again.
All that the factors are made of and make, up to the numbers of the modes, goes to a stream of its own: the first response and the first coupling of the build do not need it, nor it these, and both are small launches, which one after
the other leave much of the device idle.
"""

from pathlib import Path

import contextlib

import torch
import torch.nn.functional as Fn

from ..physical.cuda_kernel import Program, Told
from .generator import GlobalGenerator
from .split_states import INCIDENT, Modes, SplitField

AXES = slice(3, 9)                  # of a patch's features: its normal and its tangent (PatchGeometry)


def keeps_factors(model):
    """Whether KeptFactors can hold this generator's factors: the GlobalGenerator itself, or a wrapper that hands its parts on. Not where they are functions
    of more than the token and the directions of the bins: with ``sight``, what a patch sees in each bin changes also where its own token does not."""
    g = getattr(model, "_g", model)
    return isinstance(g, GlobalGenerator) and not getattr(g, "sight", 0)


@contextlib.contextmanager
def _by_tensor_cores():
    """Matrix products by the tensor cores of the device, whose factors have ten bits of mantissa: for the neural networks that make the tokens (a third of their time is three products with the form factors of all pairs of
    patches) and from them the factors. They then differ by 3e-4 of themselves; whether kept factors hold is asked with a tolerance of a tenth."""
    before, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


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
        self.c = new(self.P, self.NB, 3, self.K, 5)
        self.Q, self.receive = new(self.P, 3, model.RHO, self.K), new(self.P, 3, self.K, model.RHO)
        self.flat = new(len(self.split.flat_patches), 3, self.R, self.K)                             # a, summed over the bins; both without the generator's output scale, which the latent takes (incident)
        self.directed = torch.cat((self.split.full_patches, self.split.lobed_patches))
        self.full = new(len(self.directed), self.NB, 3, self.R, self.K)                              # a on these
        self.modes = Modes(self.split, model)
        self.change = new(self.P)                               # how far every patch is from where its c and a were made (see follow)
        self.geometry, self._asked, self._answer, self.renewed = None, None, None, 0                 # renewed: how many patches had c and a made again by the last follow()
        self._aside, self._source = None, None                  # the stream of the factors; the source state that it knows to be there
        self.program = Program(Path(__file__).with_suffix(".cu"))
        self._sets = torch.zeros(self.P, dtype=torch.uint8, device=car.device)                      # of every patch in the order of ``_all``: 0: a flat one, 2: another
        self._all = torch.cat((self.split.flat_patches, self.directed))
        self._sets[len(self.split.flat_patches):] = 2

    # ------------------------------------------------------------------------------------------------ the factors
    @torch.no_grad()
    def ahead(self, geometry, source=None):
        """Asks the device which factors hold at this geometry, for a follow() that comes later. Nothing of the factors changes here. source: the source state that incident() will be asked with, when its launches are sent off (and no
        later ones: what comes after them is not waited for)."""
        known = geometry is self.geometry or (self._asked is not None and self._asked["geometry"] is geometry)
        if known and source is None:
            return self
        with self._apart():
            if not known:
                self._ask(geometry)
        self._source = source
        return self

    beside = True                                               # whether the factors have their own stream

    @contextlib.contextmanager
    def _apart(self, wait=True):
        """The stream of the factors. wait: after all that the present one was told so far (what the factors read is on its way there, and who read what they free)."""
        if not self.token.is_cuda or not self.beside:
            yield
            return
        if self._aside is None:
            self._aside = torch.cuda.Stream(priority=-1)
        line = torch.cuda.current_stream()
        if wait:
            self._aside.wait_stream(line)
        with torch.cuda.stream(self._aside):
            yield

    def _ask(self, geometry):
        with _by_tensor_cores():
            token, axes = self.model.tokens(geometry), geometry.x[:, AXES]
        asked = self._asked = dict(geometry=geometry, token=token, axes=axes)
        if self.geometry is not None:
            change = torch.linalg.vector_norm(token - self.token, dim=1) / torch.linalg.vector_norm(self.token, dim=1)
            turn = torch.linalg.vector_norm((axes - self.axes).view(self.P, 2, 3), dim=2).amax(1)
            change = torch.maximum(change, turn)
            hold, flat = change <= self.tolerance, len(self.split.flat_patches)
            asked["change"] = torch.where(hold, change, torch.zeros_like(change))
            gone = ~hold[self._all]
            asked["order"] = torch.argsort(self._sets + (~gone).to(torch.uint8), stable=True)       # the flat ones without factors, the other flat ones, the others in the same way
            asked["many"] = self._answer = Told(torch.stack((gone[:flat].sum(), gone[flat:].sum())).to(torch.int32), self._answer)
        return self

    @torch.no_grad()
    def follow(self, geometry):
        """Brings the factors to this geometry (PatchGeometry): makes those again that do not hold there. It waits until the device has said how many (see ahead)."""
        if geometry is self.geometry:
            self.renewed = 0
            return self
        self.ahead(geometry)
        if self._aside is not None:
            torch.cuda.current_stream().wait_stream(self._aside)
        asked, self._asked = self._asked, None
        m, token = self.model, asked["token"]
        self.Q = Fn.softplus(m.head_Q(token)).view(self.P, 3, m.RHO, self.K)
        self.receive = Fn.softplus(m.head_P(token)).view(self.P, 3, self.K, m.RHO)
        flat = len(self.split.flat_patches)
        if self.geometry is None:
            order, many = torch.arange(self.P, device=token.device), (flat, self.P - flat)
        else:
            order, many, self.change = asked["order"], asked["many"].numbers().tolist(), asked["change"]
        self.geometry, self.renewed = geometry, sum(many)
        with _by_tensor_cores():
            self._renew(asked, order, many)
        return self

    def _renew(self, asked, order, many):
        """Makes c and a of so many flat and other patches again, the first ones of their kind in ``order`` (places in ``_all``)."""
        token, axes, flat = asked["token"], asked["axes"], len(self.split.flat_patches)
        zero = getattr(self.model, "zero_patches", None)
        for begin, n, of in ((0, many[0], self.flat), (flat, many[1], self.full)):
            for at in order[begin:begin + n].split(self.chunk) if n else ():
                patches = self._all[at]
                a = self._make(token, self.geometry, patches)
                if zero is not None:
                    a = a * (~zero[patches]).to(a.dtype).view(-1, 1, 1, 1, 1)
                of[at - begin] = a.sum(1) if of is self.flat else a
                self.token[patches], self.axes[patches] = token[patches], axes[patches]

    def _make(self, token, geometry, patches):
        """Makes c of these patches again and returns their a [n, NB, 3, R, K]."""
        m, n = self.model, len(patches)
        tb = m._tb(token, geometry, patches)
        self.c[patches] = Fn.softplus(m.head_c(tb)).view(n, self.NB, 3, self.K, 5)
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
    def incident(self, geometry, source, into=None):
        """The learned incident Global state E at this geometry for a split source state with moments. into: an incident state to add it to, in place of a new one."""
        with self._apart(wait=self._source is not source):
            flat, full = self._numbers(geometry, source)
        self._source = None
        if self._aside is not None:
            torch.cuda.current_stream().wait_stream(self._aside)
        E, add = SplitField.unset(self.split, INCIDENT) if into is None else into, into is not None
        self.modes.flat(E, slice(None), flat, add)
        self.modes.directed(E, full, add=add)
        return E

    def _numbers(self, geometry, source):
        """What the modes count for: ([flat patches, 3, R], summed over the bins; [the others, NB, 3, R])."""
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
        return self._given_out(self.flat, z, self.split.flat_patches), self._given_out(self.full, z, self.directed)

    def _given_out(self, a, z, patches):
        """a [patches, .., 3, R, K] times the latent z [P, 3, K, 1] of these patches: [patches, .., 3, R]."""
        if not a.is_cuda:
            return torch.matmul(a, z[patches].view(len(patches), *[1] * (a.dim() - 4), 3, self.K, 1))[..., 0]
        out = torch.empty(a.shape[:-1], dtype=torch.float32, device=a.device)
        self.program.given_out(out.numel(), a, z.contiguous(), patches.contiguous(), out[0].numel() // (3 * self.R) if len(out) else 1, self.R, self.K, out)
        return out
