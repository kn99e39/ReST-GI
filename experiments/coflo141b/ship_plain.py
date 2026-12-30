"""ship_plain.py OUT.npz: the Spaceship at frames 0, 16 and 32 on the carrier of with_carrier.py, every order of the light by repeated coupling (compose.explicit_total, 16 orders, no generator), 256 samples a pixel under the scene's filter, against 32,768 path-traced samples. The
canopy's response is compiled for the partition."""
import sys
from ship import *                                                      # noqa: F401,F403  (first)
sys.path.insert(0, str(Path.home() / "rest_coflo140/dev/b141/refs")); from scores import curve
from coflo.rendering import first_hit as F
from coflo.transport.compose import explicit_total
F.coflo_total = lambda *a, generator=None, geometry=None, **how: explicit_total(*a, orders=16, **how)
s = Ship(True).compile(); t = time.time(); d = s.canopy(); say(f"canopy {time.time() - t:.0f} s", s.carrier.NP); s.place(path_of(0), mitsuba=True)
r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=None); z, m, pics = np.load(Path.home() / "rest_coflo140/dev/b141/refs/reference_spaceship.npz"), np.load(Path.home() / "rest_coflo140/dev/b141/refs/ship_canopy.npz"), {}
for k in (0, 16, 32):
    s.place(path_of(k - 1)); r.update(); s.place(path_of(k)); r.update(); x, y, on = filtered(r, 500 + k, each=16), z[f"frame_{k}"].astype(float), m[str(k)]; pics[str(k)] = x.astype(np.float32); e = ((curve(x) - curve(y)) ** 2).mean(2); db = lambda q: -10 * np.log10(e[q].mean())
    say(k, f"all {db(on | ~on):.3f} dB, through the canopy {db(on):.3f}, rest {db(~on):.3f}, light {100 * x.mean() / y.mean():.2f} %")
np.savez_compressed(sys.argv[1], **pics); os._exit(0)
