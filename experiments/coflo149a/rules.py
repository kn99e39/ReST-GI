"""WL149A, common parts: the rules that decide which learned factors of which patches are made again after an edit, as subclasses of the canonical
KeptFactors (coflo.transport.kept_factors), which has the rule under test."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo149"))
from lib149 import *                                            # noqa: E402,F401,F403

import torch.nn.functional as Fn                                # noqa: E402

from coflo.physical.cuda_kernel import on_host, upload          # noqa: E402
from coflo.transport.kept_factors import KeptFactors            # noqa: E402


class WholePatch(KeptFactors):
    """The rule of WL149: the four factors of a patch are kept or made again together; made again on every patch of the moved object, and where the token
    is further than the tolerance from the token of the making. fresh: Q and P made anew everywhere all the same (the first half of WL149A's change)."""

    fresh = False

    @torch.no_grad()
    def follow(self, geometry):
        if geometry is self.geometry:
            self.renewed = 0
            return self
        m, token, pose = self.model, self.model.tokens(geometry), geometry.x[:, :9]
        if self.geometry is None:
            old, self.pose = np.ones(self.P, dtype=bool), pose.clone()
        else:
            change = torch.linalg.vector_norm(token - self.token, dim=1) / torch.linalg.vector_norm(self.token, dim=1)
            hold = (change <= self.tolerance) & (pose == self.pose).all(1)
            self.change, old = change * hold, ~hold.cpu().numpy()
        self.geometry, self.renewed = geometry, int(old.sum())
        at = upload(np.flatnonzero(old), torch.long)
        Q = Fn.softplus(m.head_Q(token)).view(self.P, 3, m.RHO, self.K)
        P = Fn.softplus(m.head_P(token)).view(self.P, 3, self.K, m.RHO)
        if self.fresh:
            self.Q, self.receive = Q, P
        else:
            self.Q[at], self.receive[at] = Q[at], P[at]
        scale, zero = torch.exp(m.log_scale), getattr(m, "zero_patches", None)
        for whole, of in ((self.split.flat_patches, self.flat), (self.split.full_patches, self.full)):
            rows = np.flatnonzero(old[on_host(whole)])
            for first in range(0, len(rows), self.chunk):
                k = upload(rows[first:first + self.chunk], torch.long)
                a = self._make(token, geometry, whole[k]) * scale
                if zero is not None:
                    a = a * (~zero[whole[k]]).to(a.dtype).view(-1, 1, 1, 1, 1)
                of[k] = a.sum(1) if of is self.flat else a
        self.token[at], self.pose[at] = token[at], pose[at]
        return self


class FreshWhole(WholePatch):
    fresh = True


def copied(kept, kind=None, **changes):
    """The same factors in an object of their own (of another rule: ``kind``)."""
    k = object.__new__(type(kept) if kind is None else kind)
    k.__dict__.update({n: v.clone() if torch.is_tensor(v) else v for n, v in kept.__dict__.items()})
    k.__dict__.update(changes)
    return k
