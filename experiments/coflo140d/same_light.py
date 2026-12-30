"""same_light.py SCENE OLD NEW: the traced light of the held placements 0..7 on two partitions of the same surfaces (folders with kept/ and light/), the same packets: the light of every surface must be the same but for the tracing's noise, which the
two halves of each record give. Exit 1 when a placement is off by more than its noise and by more than .1 %, or a total by more than .3 %."""
import sys, torch
name, old, new = sys.argv[1:4]; bad = 0; car = {k: torch.load(f"{f}/kept/{name}/{name}_carrier.pt", map_location="cpu", weights_only=False)["carrier"] for k, f in (("old", old), ("new", new))}; of = {k: c.patch_surface[:c.NP].long().cpu() for k, c in car.items()}; n = len(car["old"].specs)
print("patches", {k: int(c.NP) for k, c in car.items()}, "area", {k: round(float(c.patch_area[:c.NP].double().sum()), 6) for k, c in car.items()})
for i in range(8):
    s = {}
    for k, f in (("old", old), ("new", new)):
        d = torch.load(f"{f}/light/{name}/held/{i:05d}.pt", map_location="cpu", weights_only=False); s[k] = torch.stack([torch.zeros(n, 3, dtype=torch.float64).index_add_(0, of[k], x) for x in d["bins"].double().sum(2)]); s[k + "m"] = d["moves"]
    assert s["oldm"] == s["newm"]; a, b = s["old"].mean(0), s["new"].mean(0); off, noise, total = float((a - b).norm() / a.norm()), float((s["old"][0] - s["old"][1]).norm() / 2 / a.norm()), float(b.sum() / a.sum()); wrong = off > max(noise, .001) or abs(total - 1) > .003; bad += wrong
    print(f"held {i}: surfaces {100 * off:.3f} %, noise {100 * noise:.3f} %, total {total:.5f}{'  <-- off' if wrong else ''}")
print(f"placements off: {bad} of 8"); sys.exit(bad > 0)
