"""canopy.py SCENE: the compiled responses of a scene's materials and of its canopy, kept beside its carrier; and one image without a generator against the path-traced one (noise-free state read, 16 samples)"""
import os, sys
sys.path[:0] = ["C:/Projects/ReST-GI/results/spaceship/three"]
import three as T, torch, numpy as np
s = T.Three(sys.argv[1]).compile(); d = s.canopy(); v = T.S.path_of(0); s.place(v, mitsuba=True)
r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); r.update(); T.S.say("state", r.state is not None, "unmapped", getattr(r, "unmapped", None), "untraced", r.untraced)
W, H = s.adapter.resolution; y = T.references(sys.argv[1])[0]
x = sum(r.image(16, 100 + k, reconstructor=None)[0] for k in range(4)).view(H, W, 3).cpu().numpy() / 4
np.savez(T.O / sys.argv[1] / "first.npz", ours=x.astype(np.float32)); e = T.S.errors(x, y)
T.S.say(sys.argv[1], "against path tracing, frame 0, 64 samples, no generator, box filter:", e, "light %.4f of %.4f" % (x.mean(), y.mean()))
sys.stdout.flush(); os._exit(0)
