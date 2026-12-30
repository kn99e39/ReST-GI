"""run.py: the generators of the trial in the renderer (they stand in KeptFactors' place). Trial code: what is chosen gets its own place in coflo/.

    Runs(model, renderer, rest)     .ahead(geometry), .incident(geometry, source, into): the relay, and for a generator with the common latent also that, with kept factors (within 0.1)"""

import generators as G
import torch
import torch.nn.functional as Fn
from coflo.transport.kept_factors import KeptFactors, _by_tensor_cores
from coflo.transport.split_states import INCIDENT, Modes, SplitField


class Latent(KeptFactors):
    """KeptFactors for the common latent of a Relayed generator: ``lay`` is kept with c and a."""

    def __init__(self, model, states, tolerance=.1):
        super().__init__(model, states, tolerance)
        new = lambda n, *s: torch.zeros((n, *s), dtype=torch.float32, device=states.carrier.device)
        self.lay_flat, self.lay_full = new(len(self.split.flat_patches), 3, self.R), new(len(self.directed), self.NB, 3, self.R)

    def follow(self, geometry):
        if geometry is not self.geometry:
            self.ahead(geometry)
            self.now = self._asked["token"]
        return super().follow(geometry)

    def _make(self, token, geometry, patches):
        a, m, n = super()._make(token, geometry, patches), self.model, len(patches)
        raw = m.head_lay(m._tb(token, geometry, patches)).view(n, self.NB, 3, self.R) + torch.log(G.Tagged.share(geometry)).view(1, -1, 1, 1)
        lay = torch.softmax(raw.transpose(1, 2).flatten(2), 2).view(n, 3, self.NB, self.R).transpose(1, 2)
        at = self._place[patches]
        if at[0] < len(self.lay_flat):
            self.lay_flat[at] = lay.sum(1)
        else:
            self.lay_full[at - len(self.lay_flat)] = lay
        return a

    @property
    def _place(self):
        if "_at" not in self.__dict__:
            self._at = torch.empty_like(self._all).index_put_((self._all,), torch.arange(self.P, device=self._all.device))
        return self._at


class Runs:
    start = "s"

    def __init__(self, model, renderer, rest):
        self.model, self.r, self.rest, self.states, self.split = model, renderer, rest, renderer.states, renderer.states.split
        self.area, self.renewed = renderer.carrier.patch_area[:renderer.carrier.NP].float().cuda(), 0
        self.kept = Latent(model, self.states) if getattr(model, "latent", False) else None
        self.cover = isinstance(model, G.Relay)                                  # the gain follows the bare share
        self.modes, self.fixed = Modes(self.split, model), None
        self.directed = torch.cat((self.split.full_patches, self.split.lobed_patches))

    def _ready(self, geometry):
        ex = self.r.coupling.exposure
        return G.label(geometry, self.rest, self.area, None if ex is None else ex.exposed.float())

    @torch.no_grad()
    def _factors(self, geo):
        """What no edit changes: first [P, NB, 3], again [P, 3]; without the common latent also gain and lay."""
        m, own, P, NB = self.model, geo.x[:, 9:26], geo.P, geo.NB
        rho = m.albedo(geo)
        back = m.back if self.cover else lambda raw, albedo: Fn.softplus(raw) * albedo
        first = torch.stack([back(m.head_first(torch.cat((own, geo.bin_local[b].expand(P, 3), m.bin_emb[b].expand(P, -1)), 1)), rho) for b in range(NB)], 1)
        out = dict(first=first, again=back(m.head_again(own), rho))
        if self.kept is None:
            t = m.tokens(geo)
            out["token"], out["gain"] = t, None if self.cover else Fn.softplus(m.head_gain(t))
            def lay(patches):
                if self.cover:
                    return m.lays(t, geo, patches)
                raw = m.head_lay(m._tb(t, geo, patches)).view(len(patches), NB, 3, m.R_out) + torch.log(G.Tagged.share(geo)).view(1, -1, 1, 1)
                return torch.softmax(raw.transpose(1, 2).flatten(2), 2).view(len(patches), 3, NB, m.R_out).transpose(1, 2)
            out["lay_flat"] = torch.cat([lay(p).sum(1) for p in self.split.flat_patches.split(1024)]) if len(self.split.flat_patches) else torch.zeros((0, 3, m.R_out), device="cuda")
            out["lay_full"] = torch.cat([lay(p) for p in self.directed.split(1024)]) if len(self.directed) else torch.zeros((0, NB, 3, m.R_out), device="cuda")
        return out

    @torch.no_grad()
    def ahead(self, geometry):
        self._ready(geometry)
        if self.kept is not None:
            self.kept.ahead(geometry)
        return self

    @torch.no_grad()
    def relay(self, geo, moments, beside=None):
        """[P, 3]: the relayed light. beside [P, n]: more to be taken through the form factors, in the first hop's product (reading F is what such a product costs, 1.3 GB in BMW27); then (the light, F beside)."""
        f, m, more = self.fixed, self.model, None
        send = 1. / (geo.area * geo.bare.clamp_min(.02))
        if getattr(m, "bounded", False) != "flow":
            send = torch.where(geo.bare > .02, send, torch.zeros_like(send))
        B, total = m.launched(geo, moments, m.albedo(geo)) if getattr(m, "sharp", False) else (f["first"] * moments[:, :, 0]).sum(1), 0.
        with _by_tensor_cores():
            again = f["again"]
            if getattr(m, "bounded", False):
                send, again = m.held(send, again, (geo.area @ geo.F) * send)
            send = send[:, None]
            for hop in range(m.hops + 1):
                if hop == 0 and beside is not None:
                    Y = geo.F @ torch.cat((B * send, beside), 1)
                    Y, more = Y[:, :3], Y[:, 3:]
                else:
                    Y = geo.F @ (B * send)
                Y, before = Y * geo.area[:, None], B
                total = total + Y if hop else 0.
                B = again * Y
        total = total + Y * m.rest_of(B, before) if getattr(m, "tail", False) else total
        return total if beside is None else (total, more)

    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        geo, m = self._ready(geometry), self.model
        if self.fixed is None:
            self.fixed = self._factors(geo)
        moments, k, f = source.moments.view(geo.P, geo.NB, 5, 3).float(), self.kept, self.fixed
        E, add = SplitField.unset(self.split, INCIDENT) if into is None else into, into is not None
        total = self.relay(geo, moments)
        if k is None:
            if self.cover:                                                      # (of the patches whose cover is another than before alone, in a runtime; here of all)
                f["gain"] = m.gains(f["token"], geo.bare) * (geo.bare > .02).float()[:, None]
            z, lay_flat, lay_full = total * f["gain"], f["lay_flat"], f["lay_full"]
            flat, full = lay_flat * z[self.split.flat_patches][:, :, None], lay_full * z[self.directed][:, None, :, None]
        else:
            k.follow(geo)
            z, lay_flat, lay_full = total * Fn.softplus(m.head_gain(k.now)), k.lay_flat, k.lay_full
            u = torch.empty((k.P, 3, k.K, 1), dtype=torch.float32, device="cuda"); lit = torch.empty((k.P, -(-k.NB // 32)), dtype=torch.int32, device="cuda")
            x = moments.contiguous(); k.program.lit_bins(lit.numel(), x, k.NB, lit); k.program.taken_in(u.numel(), k.c, x, lit, k.K, k.NB, u)
            v = torch.matmul(k.receive, torch.matmul(k.Q, u).sum(0, keepdim=True) * torch.exp(m.log_scale + m.gain - 3.)) * (geo.bare > .5).float()[:, None, None, None]
            flat = k._given_out(k.flat, v, self.split.flat_patches) + lay_flat * z[self.split.flat_patches][:, :, None]
            full = k._given_out(k.full, v, self.directed) + lay_full * z[self.directed][:, None, :, None]
            self.renewed = k.renewed
        self.modes.flat(E, slice(None), flat, add)
        self.modes.directed(E, full, add=add)
        return E


class Kept(KeptFactors):
    def _make(self, token, geometry, patches):
        """As KeptFactors, c by the generator's own rule where it has one (generators.Hats)."""
        m, n = self.model, len(patches)
        tb = m._tb(token, geometry, patches)
        self.c[patches] = m.head_c.weights(tb) if m.hats else Fn.softplus(m.head_c(tb)).view(n, self.NB, 3, self.K, 5)
        return Fn.softplus(m.head_a(tb)).view(n, self.NB, 3, self.R, self.K)


class Bodies:
    """The runtime of RelayBody: everything learned is made once, from what the patches carry with them, and no edit changes any of it. A frame: the light taken in by every patch (c), summed over each body (Q) and given to
    its patches (P); the hops of the relay by the relation's form factors; both laid out on the patches by one table (a, and lay as its last channel)."""

    start, renewed = "s", 0

    def __init__(self, model, renderer, rest):
        self.model, self.r, self.rest, self.states, self.split = model, renderer, rest, renderer.states, renderer.states.split
        self.area, self.made = renderer.carrier.patch_area[:renderer.carrier.NP].float().cuda(), False

    def _ready(self, geometry):
        ex = self.r.coupling.exposure
        return G.label(geometry, self.rest, self.area, None if ex is None else ex.exposed.float())

    @torch.no_grad()
    def _make(self, geo):
        m, P, NB = self.model, geo.P, geo.NB
        k = self.k = Kept(m, self.states).follow(geo)                           # c, Q, P and a of every patch
        t, own, rho = m.tokens(geo), geo.x[:, 9:26], m.albedo(geo)
        self.first = None if m.sharp else torch.stack([m.back(m.head_first(torch.cat((own, geo.bin_local[b].expand(P, 3), m.bin_emb[b].expand(P, -1)), 1)), rho) for b in range(NB)], 1)
        if m.sharp:
            k.c = None                                                          # (c is read where the light is, at every build)
        self.again = m.back(m.head_again(own), rho)
        lays = lambda patches, whole: torch.cat([m.lays(t, geo, p).sum(1) if whole else m.lays(t, geo, p) for p in patches.split(512)])[..., None] if len(patches) else None
        for name, patches in (("flat", self.split.flat_patches), ("full", k.directed)):
            a = getattr(k, name); setattr(k, name, None)
            setattr(self, name, torch.cat((a, lays(patches, name == "flat")), -1).contiguous() if len(patches) else a)
            del a
        self.shares = torch.stack([Fn.softplus(h(t)).view(P, m.steps + 1, 3) for h in (m.head_share, m.head_gain)])      # [2, P, steps + 1, 3]
        self.covered = torch.stack(Fn.softplus(m.head_covered(t)).split(3, 1)) if m.apart else None                      # [2, P, 3]
        self.of = (torch.arange(int(geo.body.max()) + 1, device="cuda")[:, None] == geo.body[None]).float()              # [bodies, P]
        self.token = t
        self.power = torch.sigmoid(m.head_follow(t)) if m.follow else None
        self.scale, self.body, self.made = torch.exp(m.log_scale + m.gain - 3.), geo.body, True

    def gains(self, bare):
        """[P, 3] twice: what the cover of a patch leaves of the light within its body, and of the relayed light."""
        n = self.model.steps
        x = bare.clamp(0, 1) * n
        low = x.floor().clamp(max=n - 1)
        at, w = low.long()[None, :, None, None].expand(2, -1, 1, 3), (x - low)[None, :, None]
        return (self.shares.gather(2, at)[:, :, 0] * (1 - w) + self.shares.gather(2, at + 1)[:, :, 0] * w) * (1. if self.model.whole else (bare > .02).float()[None, :, None])

    def ahead(self, geometry):
        self._ready(geometry)
        return self

    relay = Runs.relay

    @property
    def fixed(self):
        return dict(first=self.first, again=self.again)

    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        geo = self._ready(geometry)
        if not self.made:
            self._make(geo)
        k, x = self.k, source.moments.view(geo.P, geo.NB, 5, 3).float().contiguous()
        E, add = SplitField.unset(self.split, INCIDENT) if into is None else into, into is not None
        if self.model.sharp:
            u = self.model.taken_in(self.token, geo, x)[..., None]
        else:
            u, lit = torch.empty((k.P, 3, k.K, 1), dtype=torch.float32, device="cuda"), torch.empty((k.P, -(-k.NB // 32)), dtype=torch.int32, device="cuda")
            k.program.lit_bins(lit.numel(), x, k.NB, lit)
            k.program.taken_in(u.numel(), k.c, x, lit, k.K, k.NB, u)
        g = (self.of @ torch.matmul(k.Q, u).flatten(1)).view(len(self.of), 3, -1, 1) * self.scale
        share, gain = self.gains(geo.bare) if self.covered is None else torch.where((geo.bare <= .02)[None, :, None], self.covered, self.gains(geo.bare))
        if self.model.sees:
            relayed, view = self.relay(geo, x, self.of.T * geo.bare[:, None] if self.model.by_bare else self.of.T)
            f = self.model.by_view(self.token, torch.cat((view, geo.x[:, -1:]), 1))
            share, gain, spots = share * f[:, :3], gain * f[:, 3:6], f[:, 6:]
        else:
            relayed = self.relay(geo, x)
        z = torch.cat((torch.matmul(k.receive, g[self.body])[..., 0] * share[:, :, None], (relayed * gain)[:, :, None]), 2).contiguous()
        flat, full = self._out(self.flat, z, self.split.flat_patches), self._out(self.full, z, k.directed)
        if self.model.spots:
            flat, full = G.moved(flat, spots[self.split.flat_patches][:, None]), G.moved(full, spots[k.directed][:, None, None])
        if self.power is not None:
            f = (G.spread(self.before(E) if add else self.arrive) + .02) ** self.power
            y, x = flat * f[self.split.flat_patches][:, None], full * f[k.directed][:, None, None]
            flat, full = y * (flat.sum(2, keepdim=True) / y.sum(2, keepdim=True).clamp_min(1e-30)), x * (full.sum((1, 3), keepdim=True) / x.sum((1, 3), keepdim=True).clamp_min(1e-30))
        k.modes.flat(E, slice(None), flat, add)
        k.modes.directed(E, full, add=add)
        return E

    def before(self, E1):
        """[P, nodes]: the light of the event before the learned ones on the nodes of every patch, as the coupling has just left it. On a lobed patch that it has not written out: the share of every node."""
        out = torch.empty((self.k.P, E1.flat.shape[1]), dtype=torch.float32, device="cuda")
        out[self.split.flat_patches] = E1.flat.sum(2).float()
        for i, part in enumerate(self.split.parts):
            piece = None if E1.later is None else E1.later.whole(i, len(part))
            held = piece is None or piece[1].matrix.dim() != 3 or piece[2] is not None
            out[part.patches] = E1.held[i].sum((1, 3)).float() if held else piece[1].matrix[:, :, 0].float()
        return out

    def _out(self, a, z, patches):
        out = torch.empty(a.shape[:-1], dtype=torch.float32, device=a.device)
        self.k.program.given_out(out.numel(), a, z, patches.contiguous(), out[0].numel() // (3 * self.k.R) if len(out) else 1, self.k.R, a.shape[-1], out)
        return out


class Unkept(Bodies):
    """Pictures alone, of any generator, where its factors do not fit on the card beside the states: everything is made anew, part by part, and dropped."""

    def __init__(self, model, renderer, rest):
        super().__init__(model, renderer, rest)
        self.modes, self.directed = Modes(self.split, model), torch.cat((self.split.full_patches, self.split.lobed_patches))

    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        geo, m = self._ready(geometry), self.model
        E, add = SplitField.unset(self.split, INCIDENT) if into is None else into, into is not None
        t = m.tokens(geo)
        z = m.receiver_latent(t, m.sender_latent(t, geo, source.moments.view(geo.P, geo.NB, 5, 3).float()))
        torch.cuda.empty_cache()
        of = lambda patches, whole: torch.cat([m.coefficients(t, geo, z, p).sum(1) if whole else m.coefficients(t, geo, z, p) for p in patches.split(256)])
        self.modes.flat(E, slice(None), of(self.split.flat_patches, True), add)
        self.modes.directed(E, of(self.directed, False), add=add)
        torch.cuda.empty_cache()
        return E


class Filled(Unkept):
    """A test alone: the light of ``model``, and on the patches that it gives none (less than 2 % bare) that of another generator."""

    def __init__(self, model, other, renderer, rest):
        super().__init__(model, renderer, rest)
        self.other = other

    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        geo, x = self._ready(geometry), source.moments.view(geometry.P, geometry.NB, 5, 3).float()
        E, add = SplitField.unset(self.split, INCIDENT) if into is None else into, into is not None
        have = [(m, t, m.receiver_latent(t, m.sender_latent(t, geo, x))) for m in (self.model, self.other) for t in (m.tokens(geo),)]
        closed = (geo.bare <= .02).float()

        def of(patches, whole):
            out = []
            for p in patches.split(256):
                a, b = (m.coefficients(t, geo, z, p) for m, t, z in have)
                c = a + b * closed[p].view(-1, 1, 1, 1)
                out.append(c.sum(1) if whole else c)
            return torch.cat(out)
        self.modes.flat(E, slice(None), of(self.split.flat_patches, True), add)
        self.modes.directed(E, of(self.directed, False), add=add)
        return E


class Scaled(Unkept):
    """A test alone: the light of ``model``, on every patch times a given ratio [P, 3] (the traced sum over the generated one)."""

    def __init__(self, model, ratio, renderer, rest):
        super().__init__(model, renderer, rest)
        self.ratio = ratio.cuda()

    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        geo, m = self._ready(geometry), self.model
        E, add = SplitField.unset(self.split, INCIDENT) if into is None else into, into is not None
        t = m.tokens(geo)
        z = m.receiver_latent(t, m.sender_latent(t, geo, source.moments.view(geo.P, geo.NB, 5, 3).float()))
        one = lambda p: m.coefficients(t, geo, z, p) * self.ratio[p][:, None, :, None]
        of = lambda patches, whole: torch.cat([one(p).sum(1) if whole else one(p) for p in patches.split(256)])
        self.modes.flat(E, slice(None), of(self.split.flat_patches, True), add)
        self.modes.directed(E, of(self.directed, False), add=add)
        return E


class Nothing:
    """In the generator's place: no learned light. What a generator is worth in a picture is the difference to this."""

    start, renewed = "s", 0

    def __init__(self, states):
        self.states = states

    def ahead(self, geometry):
        return self

    @torch.no_grad()
    def incident(self, geometry, source, into=None):
        if into is not None:
            return into
        E = self.states.incident()
        E.values.zero_()
        return E


def runtime(model, renderer, rest):
    return (Bodies if isinstance(model, G.RelayBody) else Runs)(model, renderer, rest)
