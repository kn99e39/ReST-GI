"""before.py: worklog 179: MaterialGroups.representatives as it was at 231bd217, word for word but for what it returns beside the picks: the reference that the picks of the repaired function are compared with."""
import torch


def representatives_before(self, per_group=1, seed=0, candidates=16):
    """({group: [(patch, q, scale)]}, unverified, {group: (candidates in their drawn order [n], whether their probe lands [n])})."""
    car = self.carrier
    gen = torch.Generator(device=car.device).manual_seed(int(seed))
    out, unverified, drawn = {}, [], {}
    for g, patches in self.coverage():
        if not len(patches):
            continue
        area = car.patch_area[patches]
        big = patches[area >= .5 * area.max()]
        pick = big[torch.randperm(len(big), generator=gen, device=car.device)[:max(candidates, per_group)]]
        q = torch.full((len(pick), 4), .5, dtype=torch.float64, device=car.device)
        good = self._lands(pick, q)
        drawn[g] = (pick.clone(), good.clone())
        if int(good.sum()) < min(per_group, len(pick)):
            unverified.append(g)
        order = torch.cat((torch.nonzero(good)[:, 0], torch.nonzero(~good)[:, 0]))[:per_group]
        pick, q = pick[order], q[order]
        _, scale = self.group_scale(pick, q)
        out[g] = [(int(p), [.5, .5, .5, .5], s.tolist()) for p, s in zip(pick, scale)]
    return out, unverified, drawn
