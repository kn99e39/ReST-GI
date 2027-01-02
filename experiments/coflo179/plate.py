"""plate.py OUT.npz: worklog 179, for the figure: Lego's sand-coloured surface (group 6). Of every patch: the centre, the normal, the area, whether its probe lands on the surface, whether the response answers there
(MaterialGroups._answers), whether it is among the large ones that can be drawn, and its place among the 16 candidates of seed 7 (-1: not drawn). Of the whole carrier: how many patches land and are silent, by surface, and whether the largest patch of a surface is one of them (the lobe of a surface is asked there)."""
import json, os, sys
from first import ROOT, helper, device_gb
helper("coflo159")
import lego as L                                                        # noqa: E402
import numpy as np, torch                                               # noqa: E401,E402
from before import representatives_before                               # noqa: E402
s = L.Lego(512); car, groups = s.carrier, s.groups
every = torch.arange(car.NP, device="cuda"); q = torch.full((car.NP, 4), .5, dtype=torch.float64, device="cuda")
p, n, _ = car.rays(every, torch.zeros_like(every), q)
lands = torch.cat([groups._lands(e, q[e]) for e in every.split(2048)]); answers = torch.cat([groups._answers(e, q[e]) for e in every.split(1024)])
big = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
for g, patches in groups.coverage():
    if len(patches): big[patches[car.patch_area[patches] >= .5 * car.patch_area[patches].max()]] = True
_, _, drawn = representatives_before(groups, per_group=1, seed=7)
place = torch.full((car.NP,), -1, dtype=torch.long, device="cuda"); place[drawn[6][0]] = torch.arange(len(drawn[6][0]), device="cuda")
by = {spec.shape_id: dict(patches=int((car.patch_surface == k).sum()), lands=int((lands & (car.patch_surface == k)).sum()), silent=int((lands & ~answers & (car.patch_surface == k)).sum()), group=int(groups.of_spec[k]),
                          large=int((big & (car.patch_surface == k)).sum()), large_silent=int((big & lands & ~answers & (car.patch_surface == k)).sum()), domain=bool(s.domains[k]), two_sided=bool(spec.two_sided)) for k, spec in enumerate(car.specs)}
for k, spec in enumerate(car.specs):                                    # the patch at which coflo.physical.response_sampling._probe_lobes asks a surface's lobe: its largest
    on = torch.nonzero(car.patch_surface == k)[:, 0]; top = int(on[torch.argmax(car.patch_area[on])])
    by[spec.shape_id].update(largest=top, largest_lands=bool(lands[top]), largest_answers=bool(answers[top]))
for name, e in by.items(): L.say(name, e)
on = groups.patch_group == 6
np.savez_compressed(sys.argv[1], centre=p[on].cpu().numpy(), normal=n[on].cpu().numpy(), area=car.patch_area[on].cpu().numpy(), lands=lands[on].cpu().numpy(), answers=answers[on].cpu().numpy(), big=big[on].cpu().numpy(),
                    place=place[on].cpu().numpy(), patch=torch.nonzero(on)[:, 0].cpu().numpy())
json.dump(dict(surfaces=by, patches=int(car.NP), land=int(lands.sum()), silent=int((lands & ~answers).sum()), large=int(big.sum()), large_silent=int((big & lands & ~answers).sum())), open(sys.argv[1].replace(".npz", ".json"), "w"), indent=1)
L.say("of", car.NP, "patches", int(lands.sum()), "land; land and are silent:", int((lands & ~answers).sum()), "| of the", int(big.sum()), "large ones:", int((big & lands & ~answers).sum()))
sys.stdout.flush(); os._exit(0)
