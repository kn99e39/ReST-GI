"""The response of a dielectric object from state to state, drawn once and kept.

Light that meets a dielectric object enters at a point of its boundary, is split by every meeting with the surface from inside
and leaves elsewhere. Where the object stands does not enter: on the boundary's own coordinates, which move with the object,
the map from the incident state to the outgoing state is always the same. The sampled operator
(coflo.transport.domain.DielectricOperator) works it out anew for every state: atoms drawn from the state, each followed
through the object, its boundary response asked at every meeting. Here the same atoms are followed once and what became of
them is kept (coflo.transport.state_matrix). A path goes through the operator's own composition
(coflo.transport.dielectric.propagate_atoms, with the boundary response the operator has, a learned one or any other). Of its
exits one is taken with a probability in proportion to the flux it carries and stands for all of them.

The state that leaves an object is not read by a camera, it lights the surfaces around it (coflo.transport.compose: a dielectric
boundary is a chain surface); there the light of thousands of entries comes together.

CompiledDomain takes the place of a DielectricOperator with the state interface in a composition on states.
"""

import torch

from .dielectric import propagate_atoms
from .state import BoundaryAtoms
from .state_matrix import StateMatrix

DT = torch.float64


class CompiledDomain:
    interface = "state"

    on_kernels = True                                           # a response asks nothing of Dr.Jit, whose launches stand in order with torch's default stream alone (FirstHitRenderer.update)

    def __init__(self, operator, **options):
        """operator: the DielectricOperator of the object, at any pose. options: of StateMatrix."""
        self.operator, self.car, self.spec, self.patches = operator, operator.car, operator.spec, operator.patches
        self.ledgers = []
        self.entries = StateMatrix(self.car, self.patches, self._follow, **options)

    def _follow(self, point, travel, number, gen):
        """StateMatrix's follow: through the operator's own composition, and of a ray's exits one."""
        op, car, n, dev = self.operator, self.car, len(point), point.device
        dom, rig = op.domain, op.rigid
        o, d = rig.to_local_p(point.to(DT)), rig.to_local_d(travel.to(DT))
        hit, t, face = dom.enter(o - d * 1e-4, d)
        inside = torch.nonzero(hit)[:, 0]
        total = torch.zeros(n, dtype=DT, device=dev)
        flux, where, way = (torch.zeros((n, 3), dtype=DT, device=dev) for _ in range(3))
        prim = torch.zeros(n, dtype=torch.long, device=dev)

        def on_exit(batch):
            a = batch.atoms
            at = inside if batch.index is None else inside[batch.index]
            w = a.flux.mean(1)
            total[at] += w
            p, u = w / total[at].clamp_min(1e-300), number[at]
            taken = u < p                                       # the exits so far stand in one place; u is spread over [0, 1) again
            number[at] = torch.where(taken, u / p.clamp_min(1e-300), (u - p) / (1 - p).clamp_min(1e-300))
            take = torch.nonzero(taken)[:, 0]
            at = at[take]
            flux[at], where[at], way[at], prim[at] = a.flux[take] / w[take, None], a.position[take], a.direction[take], a.face[take]

        if len(inside):
            atoms = BoundaryAtoms(o[inside] - d[inside] * 1e-4 + t[inside, None] * d[inside], face[inside], d[inside],
                                  torch.ones((len(inside), 3), dtype=DT, device=dev))
            self.ledgers.append(propagate_atoms(dom, op.response, atoms, gen, on_exit, max_internal_hits=op.max_internal_hits,
                                                roulette=op.roulette, rest=op.rest))
        out = torch.nonzero(total > 0)[:, 0]
        patch, bins, q, _ = car.address(torch.full((len(out),), self.spec, dtype=torch.long, device=dev), rig.to_world_p(where[out]),
                                        rig.to_world_d(way[out]), prim[out] if getattr(dom, "triangles", False) else None)
        return out, (patch, bins, q), flux[out] * total[out, None]

    def by_flux(self):
        """The response for who holds the flux at the boundary alone (StateMatrix.by_flux)."""
        return self.entries.by_flux()

    def nbytes(self):
        return self.entries.nbytes()

    def __call__(self, incident, out, *, adapter=None, launches=None, packets=None, seed=None):
        """out += D[incident], the interface of the sampled operator (which draws ``launches x packets`` atoms)."""
        return self.entries(incident, out)
