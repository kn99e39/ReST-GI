"""generators.py: candidates for a Global generator that does not read where a patch stands (trial code; what is chosen goes into coflo/transport after the merge of 140A).

The label of a patch is where and how it stood when the scene was loaded (position with octaves, normal, tangent; the world directions of its bins there). It goes with the patch: a rigid edit leaves it as it is. It tells patches
apart and nothing about the present arrangement, which comes from the form factors alone.

  Labelled   the generator as it is (same network, same size, same cost), its tokens and factors read the label in place of the present pose; the relation comes in through the messages, as before
  Carried    the factors read the label, the area and the response of the patch alone, no message and no mean: no rigid edit changes any of them. The light goes from patch to patch by the relation: what a patch
             takes in from the sources (c) is sent on by the form factors, a small matrix per patch (R) says what of it goes on, twelve times; a says how the light that has arrived lies on the patch
             common=True: the common latent of the generator as it is stands beside, for what the form factors of whole patches cannot say"""

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint

from coflo.transport.generator import DT, GlobalGenerator, PatchGeometry, mlp, rows_of
from coflo.transport.operator import bin_directions


def label(geometry, rest, area, bare=None):
    """The same inputs with the label (rest: the PatchGeometry of the scene as it was loaded) beside the present pose. bare [P]: the share of a patch on which nothing lies now."""
    geometry.label, geometry.label_world, geometry.area = rest.x[:, :9], rest.bin_world, area
    geometry.bare = torch.ones_like(area) if bare is None else bare
    geometry.body = torch.zeros(len(area), dtype=torch.long, device=area.device) if BODY is None else BODY
    return geometry


@torch.no_grad()
def arriving(renderer, s):
    """[P, nodes]: the light of the second event on the nodes of every patch, one bounce from the source state s, which stays as it is."""
    r = renderer
    second = r.states.incident()
    r.coupling.apply(r.states.respond(s), second, over=True)
    return second.marginal(torch.arange(r.carrier.NP, device="cuda")).sum(2).float()


@torch.no_grad()
def inputs_with(fast):
    """Fast.inputs (experiments/coflo140b/fast.py) with geometry.arrive."""
    r = fast.r
    r._follow()
    r.coupling.update()
    geometry = r.coupling.patch_geometry(*r.local)
    s = r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None if r.chains is None else r.chains.patches)
    geometry.arrive = spread(arriving(r, s))
    return geometry, SimpleNamespace(moments=s.moments)


_PLACES = {}


def spread(nodes):
    """[P, 16]: how light [P, nodes] lies on the 4 x 4 places of a patch, one everywhere where it lies evenly. Where things stand between a patch and the room shows here: light of the next events comes past them too."""
    s = math.isqrt(nodes.shape[1])
    if s not in _PLACES:
        x, c = torch.linspace(0, 1, s, dtype=torch.float64), (torch.arange(4, dtype=torch.float64) + .5) / 4
        line = (1 - (x[None] - c[:, None]).abs() * 4).clamp_min(0)
        line[0, x < c[0]], line[3, x > c[3]] = 1., 1.
        h = torch.ones(s, dtype=torch.float64)
        h[0] = h[-1] = .5
        T = torch.einsum("iu,jv->ijuv", line, line).reshape(16, s * s)
        _PLACES[s] = T.float().to(nodes.device), (T @ (h[:, None] * h).flatten()).float().to(nodes.device)
    T, even = _PLACES[s]
    e = nodes @ T.T / even
    return e / ((e * even).sum(1, keepdim=True) / even.sum()).clamp_min(1e-30)


def within_bin(geo, moments, patch, bins):
    """[n, 3]: where in its bin the light of these (patch, bin) pairs comes from: the direction at the mean of its two coordinates (first moments of the source state), less the bin's middle, in units of a bin; in the patch's own
    frame. A lamp seen from a patch fills a small part of a bin, and what a glossy patch hands on depends on where. The moments tell it at every build; no position is needed for it."""
    nz = int(torch.unique((geo.bin_local[:, 2] * 1e4).round()).numel())
    m = moments[patch, bins].sum(2)                                             # [n, 5]
    at = (m[:, 3:] / m[:, :1].clamp_min(1e-30)).clamp(0, 1).double()
    d = bin_directions(nz, geo.NB // nz, bins, at[:, 0], at[:, 1]).float()
    return (d - geo.bin_local[bins]) * nz


BODY = None                                                             # [P]: the rigid body a patch belongs to, 0: what stands


def bodies(objects):
    """Says which patches move as one: {name: [P] bool}."""
    global BODY
    BODY = sum((i + 1) * on.long() for i, on in enumerate(objects.values()))
    return BODY


def bare_share(exposure, P):
    x = torch.ones(P, device="cuda")
    if exposure is not None:
        code = exposure.code[:P].long()
        x[code == -2] = 0.
        for q in torch.nonzero(code >= 0)[:, 0].split(1024):
            x[q] = exposure.e[code[q]].float().mean((1, 2))
    return x


class Labelled(GlobalGenerator):
    kind = "labelled"

    def features(self, geo):
        x = torch.cat((geo.label, geo.x[:, 9:]), 1)
        angle = x[:, :3, None] * (math.pi * 2. ** torch.arange(self.octaves, device=x.device))
        return torch.cat([x, angle.sin().flatten(1), angle.cos().flatten(1)], 1) if self.octaves else x

    def _tb(self, t, geo, patches=None):
        return super()._tb(t, _Rested(geo), patches)

    def sender_latent(self, t, geo, moments):
        return super().sender_latent(t, _Rested(geo), moments)


class _Rested:
    """A geometry whose bins look where they looked when the scene was loaded."""

    def __init__(self, geo):
        self.geo = geo

    def __getattr__(self, k):
        return getattr(self.geo, "label_world" if k == "bin_world" else k)


class Carried(Labelled):
    kind = "carried"

    def __init__(self, *a, hops=12, common=False, **k):
        super().__init__(*a, **k)
        self.config.update(hops=hops, common=common)
        self.hops, self.common = hops, common
        d, K = self.config["token"], self.K
        self.own = mlp(self.FEATURES - 1 + 6 * self.octaves, d, d, 2)
        self.head_R = mlp(d, d, 3 * K * K, 1)
        self.gain = nn.Parameter(torch.zeros(()))
        with torch.no_grad():                                                   # at first a patch sends on what it reflects: R = albedo x unit matrix, nearly
            self.head_R[-1].weight.mul_(.1)
            self.head_R[-1].bias.copy_(torch.where(torch.eye(K, dtype=torch.bool), math.log(math.e - 1), -5.).expand(3, K, K).reshape(-1))
        if not common:
            for name in ("inp", "msg", "glb", "upd", "head_Q", "head_P"):
                delattr(self, name)

    def tokens(self, geo):
        """[P, d] of what a patch carries with it. With common also the tokens of the generator as it is, behind them."""
        x = self.features(geo)
        x = torch.cat((x[:, :self.FEATURES - 1], x[:, self.FEATURES:]), 1)      # without the open share, which belongs to the arrangement
        self._geo = geo
        t = self.own(x)
        self._scene = GlobalGenerator.tokens(self, geo) if self.common else None
        return t

    def albedo(self, geo):
        """[P, 3]: the mean over the four rings of the response descriptors, by the share of each in the projected solid angle (equal zenith steps in cos^2 or not: the learned R takes up the difference)."""
        r = geo.x[:, 10:26].view(-1, 4, 4)[:, :, :3]
        return r.mean(1)

    def sender_latent(self, t, geo, moments):
        """[P, 3, K] the light that arrives from the third event on, channel by channel (before a lays it out)."""
        u = super().sender_latent(t, geo, moments)
        R = Fn.softplus(self.head_R(t)).view(geo.P, 3, self.K, self.K) * self.albedo(geo)[:, :, None, None]
        area, F = geo.area[:, None, None], geo.F
        X, total = u / area, 0.
        for hop in range(self.hops + 1):
            Y = (F @ X.flatten(1)).view_as(X)
            if hop:
                total = total + Y
            if hop < self.hops:
                X = torch.einsum("pckj,pcj->pck", R, Y)
        z = total * area
        if self.common:
            z = z + torch.exp(self.gain - 3.) * GlobalGenerator.receiver_latent(self, self._scene, u)
        return z

    def receiver_latent(self, t, u):
        return u


class Tagged(Labelled):
    """The light that leaves a patch bears the patch's own code (K numbers that sum to one, learned from its label): what arrives at a patch, channel by channel, says from which kind of place it comes, and by the form factors how
    much. code [P, K]; again [P, 3, K]: the share of the light with a code that a patch sends on; c [P, NB, 3, 5]: the share of the sources' light, by bin; a as before. All from what the patch carries with it."""

    kind = "tagged"

    def __init__(self, *a, hops=12, common=False, **k):
        super().__init__(*a, **k)
        self.config.update(hops=hops, common=common)
        self.hops, self.common = hops, common
        d, K = self.config["token"], self.K
        self.own = mlp(self.FEATURES - 1 + 6 * self.octaves, d, d, 2)
        self.head_code, self.head_again = mlp(d, d, K, 1), mlp(d, d, 3 * K, 1)
        self.head_first = mlp(d + 3 + 3 + self.config["bin_embed"], d, 3 * 5, 1)
        self.gain = nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.head_again[-1].weight.mul_(.1)
            self.head_again[-1].bias.fill_(math.log(math.e - 1))
            self.head_first[-1].weight.mul_(.1)                                     # at first: the flux counts once, its first moments hardly
            self.head_first[-1].bias.copy_(torch.tensor([math.log(math.e - 1), -5., -5., -5., -5.]).repeat(3))
            self.head_a[-1].weight.mul_(.3)
        for name in ("head_c",) if common else ("inp", "msg", "glb", "upd", "head_Q", "head_P", "head_c"):
            if name != "head_c" or not common:
                delattr(self, name)

    tokens = Carried.tokens
    albedo = Carried.albedo

    def first(self, t, geo, moments):
        """[P, 3]: what the patches send back of the light of the sources."""
        patch, bins = torch.nonzero((moments != 0).flatten(2).any(2), as_tuple=True)
        x = torch.cat([t[patch], geo.label_world[patch, bins], geo.bin_local[bins], self.bin_emb[bins]], 1)
        u = torch.einsum("nckr,nrc->nc", Fn.softplus(self.head_first(x)).view(len(patch), 3, 1, 5), moments[patch, bins])
        return torch.zeros((geo.P, 3), device=t.device, dtype=torch.float64).index_add(0, patch, u.double()).float() * self.albedo(geo)

    def sender_latent(self, t, geo, moments):
        code, again = torch.softmax(self.head_code(t), 1), Fn.softplus(self.head_again(t)).view(geo.P, 3, self.K) * self.albedo(geo)[:, :, None]
        send = torch.where(geo.bare > .02, 1. / (geo.area * geo.bare.clamp_min(.02)), torch.zeros_like(geo.area))[:, None]
        B, total = self.first(t, geo, moments), 0.
        for hop in range(self.hops + 1):
            Y = (geo.F @ ((B * send)[:, :, None] * code[:, None]).flatten(1)).view(geo.P, 3, self.K) * geo.area[:, None, None]
            if hop:
                total = total + Y
            if hop < self.hops:
                B = (again * Y).sum(2)
        if self.common:
            total = total + torch.exp(self.gain - 3.) * GlobalGenerator.receiver_latent(self, self._scene, Labelled.sender_latent(self, self._scene, geo, moments))
        return total

    def receiver_latent(self, t, u):
        return u

    def coefficients(self, t, geo, z, patches):
        """a: how the light with a code lies on the patch, over its bins and places: shares that sum to one, times a factor near one for each code."""
        raw = self.head_a(self._tb(t, geo, patches)).view(len(patches), geo.NB, 3, self.R_out, self.K)
        lay = torch.softmax((raw + torch.log(self.share(geo)).view(1, -1, 1, 1, 1)).transpose(1, 2).flatten(2, 3), 2).view(len(patches), 3, geo.NB, self.R_out, self.K)
        return torch.einsum("pcbrk,pck->pbcr", lay, z[patches]) * torch.exp(self.log_scale)

    @staticmethod
    def share(geo):
        """[NB]: the bins' shares of a cosine lobe (rings of equal steps in the cosine: their projected solid angle goes with it)."""
        s = geo.bin_local[:, 2].clamp_min(1e-3)
        return s / s.sum()


class _Local(_Rested):
    """A geometry whose bins have no world directions: the factors know a bin by its direction in the patch's own frame alone."""

    def __getattr__(self, k):
        if k == "bin_world":
            return self.__dict__.setdefault("none", torch.zeros_like(self.geo.label_world))
        return getattr(self.geo, k)


class Local(Labelled):
    """As Labelled, but c and a read the direction of a bin in the patch's own frame alone (the inputs for the world direction are zero): what one patch has learned of light from a direction holds for all."""

    kind = "local"

    def _tb(self, t, geo, patches=None):
        return GlobalGenerator._tb(self, t, _Local(geo), patches)

    def sender_latent(self, t, geo, moments):
        return GlobalGenerator.sender_latent(self, t, _Local(geo), moments)


class Joined(Local):
    """As Local, and beside the common latent the light is also carried from patch to patch by the form factors (as Carried), with a small matrix R made from the token of a patch, as Q and P are."""

    kind = "joined"

    def __init__(self, *a, hops=12, **k):
        super().__init__(*a, **k)
        self.config.update(hops=hops)
        self.hops, d, K = hops, self.config["token"], self.K
        self.head_R = mlp(d, d, 3 * K * K, 1)
        self.gain = nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.head_R[-1].weight.mul_(.1)
            self.head_R[-1].bias.copy_(torch.where(torch.eye(K, dtype=torch.bool), math.log(math.e - 1), -5.).expand(3, K, K).reshape(-1))

    albedo = Carried.albedo

    def sender_latent(self, t, geo, moments):
        u = super().sender_latent(t, geo, moments)
        R = Fn.softplus(self.head_R(t)).view(geo.P, 3, self.K, self.K) * self.albedo(geo)[:, :, None, None]
        area, X, total = geo.area[:, None, None], u / geo.area[:, None, None], 0.
        for hop in range(self.hops + 1):
            Y = (geo.F @ X.flatten(1)).view_as(X)
            if hop:
                total = total + Y
            if hop < self.hops:
                X = torch.einsum("pckj,pcj->pck", R, Y)
        return GlobalGenerator.receiver_latent(self, t, u) * torch.exp(self.gain - 3.) + total * area

    def receiver_latent(self, t, u):
        return u


class Relayed(Local):
    """Two ways for the light. The relay: what a patch sends back of the sources' light (first), and of light from other patches (again), are learned functions of its material and of the direction in its own frame alone, no label
    and no place; the form factors take it from patch to patch, hops times. Any arrangement of the same materials is one that these have seen. The common latent of Local beside it, with labels, for what whole patches
    and their materials cannot say. How the relayed light lies on a patch (lay, shares that sum to one) and a factor near one come from the token. One number a colour and patch goes from hop to hop, not K."""

    kind = "relayed"

    def __init__(self, *a, hops=12, closed=True, latent=True, **k):
        """closed=False: patches of which less than half is bare are none of the common latent's business: it brings nothing there, and in a training they are left out altogether.
        latent=False: the relay alone. The tokens are then made of what a patch carries with it (label, area, response) and no edit changes any factor."""
        super().__init__(*a, **k)
        self.config.update(hops=hops, closed=closed, latent=latent)
        self.hops, self.closed, self.latent, d, e = hops, closed, latent, self.config["token"], self.config["bin_embed"]
        if not latent:
            self.own = mlp(self.FEATURES - 1 + 6 * self.octaves, d, d, 2)
            for name in ("inp", "msg", "glb", "upd", "head_Q", "head_P", "head_c", "head_a"):
                delattr(self, name)
        self.head_first, self.head_again = mlp(17 + 3 + e, 64, 3, 2), mlp(17, 64, 3, 2)
        self.head_lay, self.head_gain = mlp(d + 3 + 3 + e, d, 3 * self.R_out, 1), mlp(d, d, 3, 1)
        self.gain = nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            for head in (self.head_first, self.head_again, self.head_gain, self.head_lay):
                head[-1].weight.mul_(.1)
                head[-1].bias.fill_(math.log(math.e - 1))

    albedo = Carried.albedo

    def tokens(self, geo):
        if self.latent:
            return super().tokens(geo)
        x = self.features(geo)
        return self.own(torch.cat((x[:, :self.FEATURES - 1], x[:, self.FEATURES:]), 1))

    def relay(self, geo, moments):
        """[P, 3]: the flux that arrives on every patch from the third event on, by the relation alone."""
        own, patch, bins = geo.x[:, 9:26], *torch.nonzero((moments[:, :, 0] != 0).any(2), as_tuple=True)
        first = Fn.softplus(self.head_first(torch.cat((own[patch], geo.bin_local[bins], self.bin_emb[bins]), 1))) * moments[patch, bins, 0]
        send = torch.where(geo.bare > .02, 1. / (geo.area * geo.bare.clamp_min(.02)), torch.zeros_like(geo.area))[:, None]
        B = torch.zeros((geo.P, 3), device=own.device, dtype=torch.float64).index_add(0, patch, first.double()).float() * self.albedo(geo)
        again, total = Fn.softplus(self.head_again(own)) * self.albedo(geo), 0.
        for hop in range(self.hops + 1):
            Y = (geo.F @ (B * send)) * geo.area[:, None]
            if hop:
                total = total + Y
            B = again * Y
        return total

    def sender_latent(self, t, geo, moments):
        """[P, 3, K + 1]: the latents of the common way, already received, and behind them the relayed light."""
        relayed = (self.relay(geo, moments) * Fn.softplus(self.head_gain(t)))[:, :, None]
        self._open = (geo.bare > .5).float()
        if not self.latent:
            return relayed
        z = GlobalGenerator.receiver_latent(self, t, super().sender_latent(t, geo, moments)) * torch.exp(self.gain - 3.)
        return torch.cat((z if self.closed else z * self._open[:, None, None], relayed), 2)

    def receiver_latent(self, t, u):
        return u

    def coefficients(self, t, geo, z, patches):
        tb = self._tb(t, geo, patches)
        raw = self.head_lay(tb).view(len(patches), geo.NB, 3, self.R_out) + torch.log(Tagged.share(geo)).view(1, -1, 1, 1)
        lay = torch.softmax(raw.transpose(1, 2).flatten(2), 2).view(len(patches), 3, geo.NB, self.R_out).transpose(1, 2)
        out = lay * z[patches][:, None, :, -1:]
        if self.latent:
            a = Fn.softplus(self.head_a(tb)).view(len(patches), geo.NB, 3, self.R_out, self.K)
            out = out + torch.einsum("pbcrk,pck->pbcr", a, z[patches][:, :, :-1]) * torch.exp(self.log_scale)
        return out * self._open[patches].view(-1, 1, 1, 1) if self.training and not self.closed else out


class Relay(Labelled):
    """The relay alone, and what lies on a patch as an input. The light goes from patch to patch by the form factors, hops times; first and again are learned functions of the material and of the direction in the patch's own frame.
    What arrives on a patch is laid on it (lay) and multiplied (gain) by learned functions of what the patch carries with it (label, area, response) and, the gain, of its own bare share: where another surface lies on a
    part of the patch the relation brings less than arrives there, and how much less depends on the place. So no factor reads where a patch stands or what it sees; an edit changes the gain of those patches alone whose cover
    changes, one number a colour. Patches that are covered altogether get nothing and are left out of a training."""

    kind = "relay"

    def __init__(self, *a, hops=6, steps=8, tail=False, bounded=False, follow=False, sharp=False, **k):
        """tail: the light of all hops after the last one is the last one's, times r / (1 - r), r being what of the light was still there after the last hop: a series that has settled goes on by its largest eigenvalue. No product more.
        bounded: no patch gives back more than arrives on it (first and again are shares below one, which start at the material's albedo), and none sends more than leaves it (the column sums of the relation). So the light
        gets less from hop to hop in any arrangement whatever has been learned; without it a training finds materials that give back many times what they get, and two patches that face each other then grow without end.
        bounded="sum": the same end by one rule less strict: of the light that arrives on a patch no more than MOST may reach other patches in the next hop (again times the column sum), so a material may make up for what the
        relation loses on its way."""
        super().__init__(*a, **k)
        self.config.update(hops=hops, steps=steps, tail=tail, bounded=bounded, follow=follow, sharp=sharp)
        self.sharp = sharp                                                      # first and c read where in its bin the light comes from (within_bin)
        self.follow = follow                                                    # the light lies on the places of a patch as the light of the event before does now (spread), as far as the patch has learned to follow it
        self.hops, self.steps, self.tail, self.bounded, d, e = hops, steps, tail, bounded, self.config["token"], self.config["bin_embed"]
        for name in ("inp", "msg", "glb", "upd", "head_Q", "head_P", "head_c", "head_a"):
            delattr(self, name)
        self.own = mlp(self.FEATURES - 1 + 6 * self.octaves, d, d, 2)
        self.head_first, self.head_again = mlp(17 + 3 + e + 3 * sharp, 64, 3, 2), mlp(17, 64, 3, 2)
        self.head_lay, self.head_gain = mlp(d + 3 + e, d, 3 * self.R_out, 1), mlp(d, d, 3 * (steps + 1), 1)          # the gain: a line through steps + 1 values over the bare share
        with torch.no_grad():
            for head in (self.head_first, self.head_again, self.head_gain, self.head_lay):
                head[-1].weight.mul_(.1)
                head[-1].bias.fill_(math.log(math.e - 1))
            if follow:
                self.head_follow = mlp(d, 64, 1, 1)
                self.head_follow[-1].weight.mul_(.1), self.head_follow[-1].bias.fill_(1.)
            if bounded is True:
                self.head_first[-1].bias.zero_(), self.head_again[-1].bias.zero_()

    albedo = Carried.albedo
    MOST = .98

    def back(self, raw, albedo):
        """The share of the light that comes back of a patch: raw is what the network says."""
        return self.MOST * torch.sigmoid(raw + torch.logit(albedo.clamp(.002, self.MOST))) if self.bounded is True else Fn.softplus(raw) * albedo

    def held(self, send, again, sent):
        """(send, again) with the bound: sent is what of the light that leaves a patch reaches others.
        bounded="flow": a patch sends whether something lies on it or not, and never more than leaves it. What touches a covered patch sees it, by the form factors, as it did a moment before; were it to fall silent then, all
        that it had handed on would be gone at once, and a wall would lose 8 % of its light the moment a sofa touches it. Traced, it loses none."""
        if self.bounded == "flow":
            return send / sent.clamp_min(1.), again * (self.MOST / (again * sent.clamp_max(1.)[:, None]).clamp_min(self.MOST))
        if self.bounded is True:
            return send / sent.clamp_min(1.), again
        return send, again * (self.MOST / (again * sent[:, None]).clamp_min(self.MOST)) if self.bounded else again

    def launched(self, geo, moments, albedo):
        """[P, 3]: what every patch sends back of the sources' light."""
        own, patch, bins = geo.x[:, 9:26], *torch.nonzero((moments[:, :, 0] != 0).any(2), as_tuple=True)
        more = (within_bin(geo, moments, patch, bins),) if self.sharp else ()
        first = self.back(self.head_first(torch.cat((own[patch], geo.bin_local[bins], self.bin_emb[bins], *more), 1)), albedo[patch]) * moments[patch, bins, 0]
        return torch.zeros((geo.P, 3), device=own.device, dtype=torch.float64).index_add(0, patch, first.double()).float()

    def relay(self, geo, moments):
        """[P, 3]: the flux that arrives on every patch from the third event on, by the relation alone."""
        albedo = self.albedo(geo)
        send = 1. / (geo.area * geo.bare.clamp_min(.02))
        if self.bounded != "flow":
            send = torch.where(geo.bare > .02, send, torch.zeros_like(send))
        B = self.launched(geo, moments, albedo)
        again, total = self.back(self.head_again(geo.x[:, 9:26]), albedo), 0.
        if self.bounded:
            send, again = self.held(send, again, (geo.area @ geo.F) * send)
        send = send[:, None]
        for hop in range(self.hops + 1):
            Y, before = (geo.F @ (B * send)) * geo.area[:, None], B
            if hop:
                total = total + Y
            B = again * Y
        return total + Y * self.rest_of(B, before) if self.tail else total

    @staticmethod
    def rest_of(B, before):
        """[1, 3]: the sum of the hops to come over the last one."""
        r = (B.sum(0, keepdim=True) / before.sum(0, keepdim=True).clamp_min(1e-30)).clamp(0., .95)
        return r / (1 - r)

    def tokens(self, geo):
        x = self.features(geo)
        return self.own(torch.cat((x[:, :self.FEATURES - 1], x[:, self.FEATURES:]), 1))

    def gains(self, t, bare):
        v = Fn.softplus(self.head_gain(t)).view(-1, self.steps + 1, 3)
        x = bare.clamp(0, 1) * self.steps
        low = x.floor().clamp(max=self.steps - 1)
        at = low.long()[:, None, None].expand(-1, 1, 3)
        return (v.gather(1, at)[:, 0] * (1 - (x - low))[:, None] + v.gather(1, at + 1)[:, 0] * (x - low)[:, None])

    def sender_latent(self, t, geo, moments):
        self._open = torch.ones_like(geo.bare) if getattr(self, "whole", False) else (geo.bare > .02).float()
        return (self.relay(geo, moments) * self.gains(t, geo.bare))[:, :, None]

    def receiver_latent(self, t, u):
        return u

    def lays(self, t, geo, patches):
        """[n, NB, 3, R]: the shares of the bins and places of a patch in the light that arrives on it; they sum to one."""
        n = len(patches)
        x = torch.cat([t[patches][:, None].expand(n, geo.NB, -1), torch.cat([geo.bin_local, self.bin_emb], 1)[None].expand(n, -1, -1)], 2)
        raw = self.head_lay(x).view(n, geo.NB, 3, self.R_out) + torch.log(Tagged.share(geo)).view(1, -1, 1, 1)
        return torch.softmax(raw.transpose(1, 2).flatten(2), 2).view(n, 3, geo.NB, self.R_out).transpose(1, 2)

    def followed(self, t, geo, coef, patches, power=None):
        """The coefficients [n, NB, 3, 16] moved between the places of each patch, no light more or less."""
        if not self.follow and power is None:
            return coef
        power = torch.sigmoid(self.head_follow(t[patches])) if power is None else power
        y = coef * ((geo.arrive[patches] + .02) ** power)[:, None, None]
        return y * (coef.sum((1, 3), keepdim=True) / y.sum((1, 3), keepdim=True).clamp_min(1e-30))

    def coefficients(self, t, geo, z, patches):
        return self.followed(t, geo, self.between(t, geo, z, patches), patches, getattr(self, "power", None))

    def between(self, t, geo, z, patches):
        return self.lays(t, geo, patches) * (z[patches][:, :, -1] * self._open[patches][:, None])[:, None, :, None]


class RelayCodes(Relay):
    """As Relay, and the light that leaves a patch bears the patch's code (codes shares that sum to one, from its label): a patch has a gain for the light of every code, since what the relation misses for the light from within
    an object is not what it misses for the light of the room."""

    kind = "relay_codes"

    def __init__(self, *a, codes=4, **k):
        super().__init__(*a, **k)
        self.config.update(codes=codes)
        self.codes, d = codes, self.config["token"]
        self.head_code, self.head_gain = mlp(d, d, codes, 1), mlp(d, d, 3 * (self.steps + 1) * codes, 1)
        with torch.no_grad():
            self.head_gain[-1].weight.mul_(.1)
            self.head_gain[-1].bias.fill_(math.log(math.e - 1))

    def gains(self, t, bare):
        """[P, 3, codes]"""
        v = Fn.softplus(self.head_gain(t)).view(-1, self.steps + 1, 3, self.codes)
        x = bare.clamp(0, 1) * self.steps
        low = x.floor().clamp(max=self.steps - 1)
        at, w = low.long()[:, None, None, None].expand(-1, 1, 3, self.codes), (x - low)[:, None, None]
        return v.gather(1, at)[:, 0] * (1 - w) + v.gather(1, at + 1)[:, 0] * w

    def sender_latent(self, t, geo, moments):
        self._open = (geo.bare > .02).float()
        own, patch, bins = geo.x[:, 9:26], *torch.nonzero((moments[:, :, 0] != 0).any(2), as_tuple=True)
        first = Fn.softplus(self.head_first(torch.cat((own[patch], geo.bin_local[bins], self.bin_emb[bins]), 1))) * moments[patch, bins, 0]
        send = torch.where(geo.bare > .02, 1. / (geo.area * geo.bare.clamp_min(.02)), torch.zeros_like(geo.area))[:, None]
        B = torch.zeros((geo.P, 3), device=own.device, dtype=torch.float64).index_add(0, patch, first.double()).float() * self.albedo(geo)
        again, code, gain, total = Fn.softplus(self.head_again(own)) * self.albedo(geo), torch.softmax(self.head_code(t), 1), self.gains(t, geo.bare), 0.
        for hop in range(self.hops + 1):
            Y, before = (geo.F @ ((B * send)[:, :, None] * code[:, None]).flatten(1)).view(geo.P, 3, self.codes) * geo.area[:, None, None], B
            if self.within:                                                     # what goes on to the next patch is what has arrived, with its gain
                Y = Y * gain
            total = total + Y if hop else 0.
            B = again * Y.sum(2)
        if self.tail:
            total = total + Y * self.rest_of(B, before)[:, :, None]
        return (total if self.within else total * gain).sum(2, keepdim=True)

    within = False


class Hats(nn.Module):
    """In head_c's place: the five weights of (flux, its first moments of su, sv, az, ap) from nine that are not negative: one for the flux and one for each end of the four coordinates. w (1 - x) + v x = w + (v - w) x: a table
    of five as before, linear in the light. """

    def __init__(self, net, K):
        super().__init__()
        self.net, self.K = net, K
        with torch.no_grad():
            net[-1].bias.fill_(-2.)

    def weights(self, x):
        h = Fn.softplus(self.net(x)).view(*x.shape[:-1], 3, self.K, 9)
        low, high = h[..., 1:5], h[..., 5:]
        return torch.cat((h[..., :1] + low.sum(-1, keepdim=True), high - low), -1)


def moved(coef, by):
    """Coefficients [n, .., 3, places] times ``by`` over the places, as much light in all as before."""
    y, over = coef * by, tuple(i for i in range(1, coef.dim()) if i != coef.dim() - 2)
    return y * (coef.sum(over, keepdim=True) / y.sum(over, keepdim=True).clamp_min(1e-30))


class RelayBody(Relay):
    """As Relay between things, and beside it the low-rank factors c, Q, P, a within each rigid body: light that a body's patches take in from the sources and that comes to patches of the same body after bounces on it. How a
    body passes light on within itself does not change when it moves, and in the frames of its own patches the factors do not either: they read the label and a bin's direction in the patch's frame, so none is ever made again,
    and they keep apart from where the light came, which a form factor cannot (the chrome in a headlight). What stands is a body too. No light goes from one body to another but by the relation."""

    kind = "relay_body"
    SENDER_PATCHES = 512                                                # (memory in a training alone)

    def __init__(self, *a, hops=4, steps=8, tail=True, bounded="sum", follow=False, sharp=False, own_of=0, sees=0, by_bare=False, hats=False, spots=False, whole=False, apart=False, **k):
        """own_of: the number of patches, each of which then has a learned vector of its own that is added to its token (0: none). The factors belong to the patches and not to places, so what is learned for a patch holds wherever it
        stands; from the label alone one small network has to tell eighteen thousand patches apart, and the chrome in a headlight is a hundred of them.
        sees: the number of bodies (0: off). The two gains of a patch then also follow how much of its view every body fills now (row sums of the form factors, body by body) and how much is open: a wall gets less light beside a
        sofa that has come near. Six numbers a patch; the factors stay as they are."""
        super().__init__(*a, hops=hops, steps=steps, tail=tail, bounded=bounded, follow=follow, sharp=sharp, **k)
        full, d = GlobalGenerator(*a, **k), self.config["token"]
        self.config.update(own_of=int(own_of), sees=int(sees), by_bare=by_bare, hats=hats, spots=spots, whole=whole, apart=apart)
        self.apart = apart                                                      # patches that are covered altogether have gains of their own, which no line joins to those of the others: no light comes to them by the relation, so theirs grow large
        self.whole = whole                                                      # covered patches have light too. The camera does not see them, but the form factors and the coupling do: with none on them a wall beside a sofa that touches it loses 15 % of what arrives
        self.spots = spots                                                      # the view also says on which of its 4 x 4 places the light lies: beside a sofa a wall patch gets it on the side that is not behind it
        self.hats = hats
        self.by_bare = by_bare                                                  # the view counts the bare part of what fills it: the one input that tells a wall that a sofa touches from one that it stands near
        self.sees = int(sees)
        if sees:
            self.head_sees = mlp(d + int(sees) + 1, 64, 6 + 16 * spots, 1)
            with torch.no_grad():
                self.head_sees[-1].weight.mul_(.1), self.head_sees[-1].bias.zero_()
        self.vector = nn.Parameter(torch.zeros((int(own_of), d))) if own_of else None
        for name in ("head_c", "head_a", "head_Q", "head_P"):
            setattr(self, name, getattr(full, name))
        if hats:                                                                # c rises or falls over a patch and over a bin (Hats); in the generator as it is it can only rise with each of the four coordinates
            self.head_c[-1] = nn.Linear(self.head_c[-1].in_features, 3 * self.K * 9)
            self.head_c = Hats(self.head_c, self.K)
        self.head_share, self.gain = mlp(d, d, 3 * (steps + 1), 1), nn.Parameter(torch.zeros(()))
        self.head_covered = mlp(d, d, 6, 1) if apart else None
        with torch.no_grad():
            self.head_share[-1].weight.mul_(.1)
            self.head_share[-1].bias.fill_(math.log(math.e - 1))
            if apart:
                self.head_covered[-1].weight.mul_(.1), self.head_covered[-1].bias.fill_(math.log(math.e - 1))

    _tb = Local._tb

    def tokens(self, geo):
        t = super().tokens(geo)
        return t if self.vector is None else t + self.vector

    def gains(self, t, bare, head=None):
        v = Fn.softplus((head or self.head_gain)(t)).view(-1, self.steps + 1, 3)
        x = bare.clamp(0, 1) * self.steps
        low = x.floor().clamp(max=self.steps - 1)
        at = low.long()[:, None, None].expand(-1, 1, 3)
        out = v.gather(1, at)[:, 0] * (1 - (x - low))[:, None] + v.gather(1, at + 1)[:, 0] * (x - low)[:, None]
        if self.apart:
            own = Fn.softplus(self.head_covered(t))[:, :3] if head is self.head_share else Fn.softplus(self.head_covered(t))[:, 3:]
            out = torch.where((bare <= .02)[:, None], own, out)
        return out

    def taken_in(self, t, geo, moments):
        """[P, 3, K]: as GlobalGenerator.sender_latent, c read at the direction that the light of a bin comes from (in the place of the direction in the world)."""
        patch, bins = torch.nonzero((moments != 0).flatten(2).any(2), as_tuple=True)
        off = within_bin(geo, moments, patch, bins) if self.sharp else torch.zeros((len(patch), 3), device=t.device)

        def part(t, p, b, off):
            x = torch.cat([rows_of(t, p), off, geo.bin_local[b], rows_of(self.bin_emb, b)], 1)
            c = self.head_c.weights(x) if self.hats else Fn.softplus(self.head_c(x)).view(len(p), 3, self.K, 5)
            u = torch.einsum("nckr,nrc->nck", c, moments[p, b])
            return u.new_zeros((geo.P, 3, self.K), dtype=DT).index_add(0, p, u.to(DT)).to(u.dtype)
        rows = zip(*(x.split(1 << 16) for x in (patch, bins, off)))
        return sum(checkpoint(part, t, p, b, o, use_reentrant=False) if torch.is_grad_enabled() else part(t, p, b, o) for p, b, o in rows)

    def view(self, geo):
        """[P, bodies + 1]: the share of a patch's view that every body fills, and the open share."""
        of = Fn.one_hot(geo.body, self.sees).float()
        return torch.cat((geo.F @ (of * geo.bare[:, None] if self.by_bare else of), geo.x[:, -1:]), 1)

    def by_view(self, t, view):
        """[P, 6] ([P, 22] with spots, the places behind): what the view makes of the gains of the light within the body and of the relayed light, a factor between 1/4.5 and 4.5."""
        return torch.exp(1.5 * torch.tanh(self.head_sees(torch.cat((t, view), 1))))

    def within(self, t, body, u):
        """[P, 3, K] of the latents u [P, 3, K]: summed over the patches of each body alone."""
        P = len(t)
        Q, Pm = Fn.softplus(self.head_Q(t)).view(P, 3, self.RHO, self.K), Fn.softplus(self.head_P(t)).view(P, 3, self.K, self.RHO)
        g = torch.einsum("pcrk,pck->pcr", Q, u)
        g = g.new_zeros((int(body.max()) + 1, 3, self.RHO), dtype=torch.float64).index_add(0, body, g.double()).float()
        return torch.einsum("pckr,pcr->pck", Pm, g[body]) * torch.exp(self.gain - 3.)

    def sender_latent(self, t, geo, moments):
        """[P, 3, K + 1]: the latents of the body, already received, and behind them the light from the relation."""
        u = self.taken_in(t, geo, moments) if self.sharp or self.hats else GlobalGenerator.sender_latent(self, t, _Local(geo), moments)
        z = self.within(t, geo.body, u) * self.gains(t, geo.bare, self.head_share)[:, :, None]
        relayed = super().sender_latent(t, geo, moments)
        if self.sees:
            f = self.by_view(t, self.view(geo))[:, :, None]
            z, relayed, self._spots = z * f[:, :3], relayed * f[:, 3:6], f[:, 6:, 0]
        return torch.cat((z, relayed), 2)

    def coefficients(self, t, geo, z, patches):
        spots = getattr(self, "_spots", None)

        def whole(t, z, patches):
            a = Fn.softplus(self.head_a(self._tb(t, geo, patches))).view(len(patches), geo.NB, 3, self.R_out, self.K)
            within = torch.einsum("pbcrk,pck->pbcr", a, z[patches][:, :, :-1]) * torch.exp(self.log_scale) * self._open[patches].view(-1, 1, 1, 1)
            out = self.followed(t, geo, self.between(t, geo, z, patches) + within, patches, getattr(self, "power", None))
            return moved(out, spots[patches][:, None, None]) if self.spots else out
        if not torch.is_grad_enabled():
            return whole(t, z, patches)
        return torch.cat([checkpoint(whole, t, z, p, use_reentrant=False) for p in patches.split(256)])        # (small parts, made again in the backward pass: memory alone)


class Relative(Labelled):
    """The learned Global transport as it is (tokens, common latent, factors c, Q, P, a), told where things stand by their places relative to one another in place of the places themselves (worklog 160B).

    A patch keeps its label, a place on its own body. A message brings, beside what patch p sees (the form factors' mean of the senders' numbers, as before), where p sees it: for some of these numbers v also
        sum over j of F_pj v_j (x_j - x_p), in p's own frame (tangent, bitangent, normal), over s_p,
        s_p^2 = sum over j of F_pj |x_j - x_p|^2, a mean distance to what p sees; its logarithm is an input of the token.
    By Cauchy-Schwarz the vectors are no longer than the root mean square of v. Nothing changes when everything is shifted or turned together. The sum falls apart into sums over j alone, F (v x) - (F v) x_p, so it takes no
    pass over pairs of patches: with S numbers and V vectors a round multiplies F by S + 4 V columns, and token = S + 4 V keeps the cost of the present generator."""
    kind = "relative"

    def __init__(self, *a, vectors=16, **k):
        super().__init__(*a, **k)
        d = self.config["token"]; self.config.update(vectors=vectors); self.vectors, self.scalars = vectors, d - 4 * vectors
        if self.scalars < 1: raise ValueError(f"{vectors} vectors take {4 * vectors} of {d} columns")
        self.inp = mlp(self.FEATURES + 1 + 6 * self.octaves, d, d, 1)
        self.msg = nn.ModuleList([nn.Linear(d, self.scalars + vectors) for _ in range(self.rounds)])

    @staticmethod
    def around(geo):
        """(x [P, 3], the patches' own axes [P, 3 axes, 3], s [P, 1]) of the present arrangement."""
        x, n, t = geo.x[:, :3], geo.x[:, 3:6], geo.x[:, 6:9]
        M = geo.F @ torch.cat((torch.ones_like(x[:, :1]), x, (x * x).sum(1, keepdim=True)), 1)
        square = M[:, 4:] - 2 * (M[:, 1:4] * x).sum(1, keepdim=True) + M[:, :1] * (x * x).sum(1, keepdim=True)
        return x, torch.stack((t, torch.linalg.cross(n, t), n), 1), square.clamp_min(1e-7).sqrt()         # (1e-7: what float32 leaves of a difference of numbers about one)

    def tokens(self, geo):
        x, axes, s = self.around(geo); V, S = self.vectors, self.scalars
        t = self.inp(torch.cat((self.features(geo), s.log()), 1))
        for l in range(self.rounds):
            v = self.msg[l](t); w = v[:, S:]
            m = geo.F @ torch.cat((v, (w[:, :, None] * x[:, None]).flatten(1)), 1)
            seen, moment = m[:, S:S + V], m[:, S + V:].view(-1, V, 3)
            where = torch.einsum("pvc,pac->pva", moment - seen[:, :, None] * x[:, None], axes) / s[:, :, None]
            g = self.glb[l](t).mean(0, keepdim=True).expand_as(t)
            t = t + self.upd[l](torch.cat((t, m[:, :S + V], where.flatten(1), g), 1))
        return t


KINDS = dict(relative=Relative, relay_body=RelayBody, relay_codes=RelayCodes, relay=Relay, plain=GlobalGenerator, labelled=Labelled, carried=Carried, tagged=Tagged, local=Local, joined=Joined, relayed=Relayed)


def make(kind, **config):
    m = KINDS[kind](**config)
    m.config["kind"] = kind
    return m


def load(path, device="cuda"):
    d = torch.load(path, map_location="cpu", weights_only=False)
    c = dict(d["config"])
    m = make(c.pop("kind", "plain"), **c)
    m.load_state_dict(d["state"])
    return m.to(device).eval(), d["meta"]
