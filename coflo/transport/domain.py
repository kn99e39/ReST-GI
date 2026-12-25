"""Dielectric optical domain as an intrinsic response on functional states (WL139 B2e).

The domain's response D maps the incident state on its boundary addresses (7 x 7 lattice) to the outgoing state on
the same boundary (5 x 11), one interaction per excursion (WL101 event counting, as the medium): the incident flux
on the boundary becomes boundary atoms entering the domain; the WL130B composition (coflo.transport.dielectric.propagate_atoms:
the learned medium-aware boundary response at every interface event and the exact internal coupling between them)
returns the exit atoms of every order, including the exterior reflection; the exits are encoded at their boundary
addresses. This is the manuscript's optical-domain composition (Eq. 2) with the functional state as its exterior
interface.

Exterior interface. With interface="rays" (default) the domain exchanges rays with the exterior on both sides, as
in the WL130B composition (ray-level incidence into the domain, exit atoms coupled to the room):
  - incidence: the coupled or emitted rays that reached the boundary (incident.boundary,
    coflo.transport.coupling.BoundaryRays); an incident state without rays (the learned Global state E) is sampled
    instead;
  - exits: encoded at their boundary addresses in the outgoing state (what the camera reads on the boundary) and also
    kept as rays (out.exits, ExitRays), which the next coupling traces in place of the boundary rows of the outgoing
    state (coflo.transport.compose._couple).
With interface="state" the incident state on the boundary is always sampled into atoms and the exits live only in the
outgoing state. The state interface is kept as the information-loss diagnostic: a smooth dielectric maps direction
sharply into exit position and direction (and focuses exits into caustics on the receivers), which the lattices'
directional bins (64 over the hemisphere) blur (WL139 B2e checks).

The boundary response is the frozen WL130B network (coflo.materials.dielectric.LearnK); PhysK gives the physical
control arm through the same composition. The domain geometry (coflo.geometry.convex.Domain, object-local) and its
rigid pose must describe the carrier surface the domain occupies.
"""

import torch

from .dielectric import propagate_atoms
from .state import BoundaryAtoms

DT = torch.float64


class ExitRays:
    """Exit rays of domain operators kept beside an outgoing state: per boundary spec, world points, departure
    directions and flux (already per launch, as the state holds it). float32 storage."""

    def __init__(self):
        self.rows = {}

    def add(self, spec, point, direction, flux):
        self.rows.setdefault(int(spec), []).append((point.float(), direction.float(), flux.float()))

    def specs(self):
        return [s for s, r in self.rows.items() if r]

    def get(self, spec):
        rows = self.rows.get(int(spec), [])
        if not rows:
            return None
        return tuple(torch.cat([r[i] for r in rows]) for i in range(3))

    def thin(self, spec, count, generator):
        """Reduce a boundary's rays to at most about `count`, unbiased: a ray of flux f stays with probability
        min(1, f / t) and weight 1 / probability, t set by the count. A ray splits at every internal hit and an exit
        may reach the domain again, so without a bound the number of rays can grow with every bounce."""
        if sum(len(r[0]) for r in self.rows.get(int(spec), [])) <= count:
            return
        p, d, f = self.get(spec)
        w = f.double().max(1).values
        order = torch.sort(w, descending=True).values
        rest = order.flip(0).cumsum(0).flip(0)                  # flux from rank i on
        rank = torch.arange(len(w), device=w.device)
        t = rest / (count - rank).clamp_min(1)                  # threshold when the first `rank` rays are kept surely
        first = int(torch.nonzero(order <= t)[0, 0])
        keep_p = (w / t[first]).clamp_max(1.)
        at = torch.cumsum(keep_p, 0) - torch.rand((), dtype=torch.float64, device=w.device, generator=generator)
        keep = torch.ceil(at) > torch.ceil(at - keep_p)         # systematic sampling
        self.rows[int(spec)] = [(p[keep], d[keep], (f[keep].double() / keep_p[keep, None]).float())]

    def bound(self, spec, count, generator):
        """thin() while the rays of one response are still being added: above 8 x count they are reduced to 4 x count.
        An atom gives an exit at every internal hit, so a state sampled on the boundary can otherwise hold tens of
        rays an atom until the closing thin()."""
        if sum(len(r[0]) for r in self.rows.get(int(spec), [])) > 8 * count:
            self.thin(spec, 4 * count, generator)


class DielectricOperator:
    def __init__(self, carrier, spec_index, domain, rigid, response, max_internal_hits=64, chunk=1 << 19,
                 interface="rays", state_atoms=None, roulette=None, rest=0., stratified=False):
        """state_atoms: atoms drawn in all when the incident state on the boundary is sampled, in place of the
        composition's launches x packets (a count chosen for the rays of a whole scene; the boundary's state is a
        small part of it). roulette, rest: unbiased early end of atoms inside the domain and the share of the flux
        at which the propagation ends (propagate_atoms). stratified: the atoms of the boundary's state are drawn one
        per equal step of its flux (FunctionalField.draw)."""
        if interface not in ("rays", "state"):
            raise ValueError(f"Unknown interface {interface!r}")
        self.car, self.spec, self.chunk, self.interface = carrier, spec_index, chunk, interface
        self.domain, self.rigid, self.response = domain, rigid, response
        self.max_internal_hits, self.state_atoms, self.roulette = max_internal_hits, state_atoms, roulette
        self.rest, self.stratified = rest, stratified
        self.patches = torch.nonzero(carrier.patch_surface == spec_index)[:, 0]
        self.ledgers = []

    def __call__(self, incident, out, *, adapter=None, launches, packets, seed):
        """out += D[incident]: ray-level incidence when the incident state carries rays for this boundary and the
        interface is "rays", else launches x packets atoms sampled from the incident state on the boundary. With the
        ray interface the exits are also kept as rays in out.exits."""
        car = self.car
        gen = torch.Generator(device=car.device).manual_seed(int(seed))
        surface_of = lambda n: torch.full((n,), self.spec, dtype=torch.long, device=car.device)
        rig = self.rigid
        self.ledgers = []
        self.used = "state"
        budget = packets                                        # rays the response keeps for the next coupling

        exits = None
        if self.interface == "rays":
            exits = getattr(out, "exits", None)
            if exits is None:
                exits = out.exits = ExitRays()

        def on_exit(batch, scale):
            a = batch.atoms
            keep = a.flux.max(1).values > 0
            if not bool(keep.any()):
                return
            p, d = rig.to_world_p(a.position[keep]), rig.to_world_d(a.direction[keep])
            # the boundary of a mesh domain is addressed by the triangle of the exit
            prim = a.face[keep] if getattr(self.domain, "triangles", False) else None
            pa, ba, qa, _ = car.address(surface_of(len(p)), p, d, prim)
            out.add(pa, ba, qa, a.flux[keep] * scale)
            if exits is not None:
                exits.add(self.spec, p, d, a.flux[keep] * scale)
                exits.bound(self.spec, budget, gen)

        rays = getattr(incident, "boundary", None)
        rays = rays.get(self.spec) if (self.interface == "rays" and rays is not None) else None
        if rays is not None:
            self.used = "rays"
            point, travel, flux = rays
            self._propagate(point, travel, flux, gen, lambda b: on_exit(b, 1.0))
            exits.thin(self.spec, packets, gen)
            return out
        local = incident.compact(self.patches)                 # the boundary rows alone
        if self.state_atoms is not None:
            launches = max(1, -(-int(self.state_atoms) // int(packets)))
            packets = -(-int(self.state_atoms) // launches)
        for _ in range(launches):
            patch, bins, q, flux = local.draw(packets, gen, stratified=self.stratified and not getattr(local, "streamed", False))
            if len(patch) == 0:
                break
            point, _, w = car.rays(self.patches[patch], bins, q)
            self._propagate(point, -w, flux, gen, lambda b: on_exit(b, 1.0 / launches))
        if exits is not None:
            exits.thin(self.spec, packets, gen)
        return out

    def _propagate(self, point, travel, flux, gen, on_exit):
        """WL130B composition of the world rays (hit point on the boundary, travel direction, RGB flux)."""
        dom, rig = self.domain, self.rigid
        for c0 in range(0, len(point), self.chunk):
            sl = slice(c0, c0 + self.chunk)
            o = rig.to_local_p(point[sl].to(DT))
            d = rig.to_local_d(travel[sl].to(DT))
            hit, t, f = dom.enter(o - d * 1e-4, d)
            if not bool(hit.any()):
                continue
            atoms = BoundaryAtoms(o[hit] - d[hit] * 1e-4 + t[hit, None] * d[hit], f[hit], d[hit], flux[sl][hit].to(DT))
            self.ledgers.append(propagate_atoms(dom, self.response, atoms, gen, on_exit,
                                                max_internal_hits=self.max_internal_hits, roulette=self.roulette,
                                                rest=self.rest))
