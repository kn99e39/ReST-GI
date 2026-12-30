"""parts.py WHICH [PLACEMENTS]: worklog 140E, before the light of the second stage: for placements of the set ``many`` the time of a trace of each part of light.py (near, rest) and the noise that it leaves on the patches of the ship and of everything, from two traces each."""
from light import *                                                     # noqa: F401,F403  (first)

which, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2; s = Three(which); s.stand(FRAME0, mitsuba=True); depth = int(s.P["depth"]); NP = s.carrier.NP; sur = s.carrier.patch_surface[:NP].long()
ship = torch.tensor([x.shape_id in s.moving for x in s.carrier.specs], device="cuda")[sur] & ~s.clear[:NP]
for i in range(n):
    v = drawn("many", i); s.stand(v, mitsuba=True); logs = [[], []]
    for h in (0, 1): traced(s, v, depth, 77_000_000 + 1000 * i + 500 * h, near=(24, 1), rest=1, reach=3., log=logs[h])
    parts = [[l[k][1].sum(1) for l in logs] for k in (0, 1)]; whole = sum((p[0] + p[1]) / 2 for p in parts)
    for k, name in enumerate(("near", "rest")):
        a, b = parts[k]; noise = lambda on: 100 * float((a - b)[on].norm()) / math.sqrt(2) / float(whole[on].norm()); every = torch.ones(NP, dtype=torch.bool, device="cuda")
        say(which, i, f"{name}: {logs[1][k][0]:.2f} s a trace, noise of one trace: ship {noise(ship):.1f} %, all {noise(every):.1f} %, share of the ship's light {100 * float((a + b)[ship].sum() / 2 / whole[ship].sum()):.0f} %")
print("OK", flush=True); os._exit(0)
