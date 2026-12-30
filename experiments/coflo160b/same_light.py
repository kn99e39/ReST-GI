"""same_light.py SCENE OLD_KEPT OLD_LIGHT NEW_KEPT NEW_LIGHT: the traced light of the held placements 0..7 on two partitions of the same surfaces, the same packets: the light of every surface must be the same, however it is cut.
Prints per placement the relative L2 of the surfaces' sums and the ratio of the totals; exit 1 when one is off by more than .5 %."""
import sys, torch
name, ok, ol, nk, nl = sys.argv[1:6]; car = {k: torch.load(f"{f}/{name}/{name}_carrier.pt", map_location="cpu", weights_only=False)["carrier"] for k, f in (("old", ok), ("new", nk))}
of = {k: c.patch_surface[:c.NP].long().cpu() for k, c in car.items()}; n = max(int(v.max()) for v in of.values()) + 1; worst = 0.
print("patches", {k: int(c.NP) for k, c in car.items()}, "area", {k: float(c.patch_area[:c.NP].double().sum()) for k, c in car.items()})
for i in range(8):
    s = {}
    for k, f in (("old", ol), ("new", nl)):
        d = torch.load(f"{f}/held/{i:05d}.pt", map_location="cpu", weights_only=False); b = d["bins"].double().sum(2) if d["bins"].dim() == 4 else d["bins"].double().sum(1)[None]
        s[k] = torch.stack([torch.zeros(n, 3, dtype=torch.float64).index_add_(0, of[k], x) for x in b]).mean(0); s[k + "m"] = d["moves"]
    assert s["oldm"] == s["newm"]; off = float((s["old"] - s["new"]).norm() / s["old"].norm()); total = float(s["new"].sum() / s["old"].sum()); worst = max(worst, off, abs(total - 1)); print(f"held {i}: surfaces {100 * off:.3f} %, total {total:.5f}")
print("WORST %.3f %%" % (100 * worst)); sys.exit(worst > .005)
