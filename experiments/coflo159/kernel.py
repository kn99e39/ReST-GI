"""kernel.py [walks, power of two]: the node kernel of Lego's yellow parts for the carrier in COFLO159_KEPT, from physical walks by the kernels (KernelScene.wander); kept there as medium_kernel.pt"""
import sys
from lego import *                                                      # noqa: F401,F403
from coflo.physical.scene_kernel import KernelScene
s = Lego(64); k, many = s.spec["yellow"], 1 << int(sys.argv[1] if len(sys.argv) > 1 else 26); K = KernelScene(s.adapter, s.carrier); said = [time.time()]


def log(d):
    if d["walks"] >> 24 != (d["walks"] - (1 << 20)) >> 24: say(f"{d['walks'] / 1e6:.0f} M walks, {time.time() - said[0]:.0f} s")


kernel = MT.train_node_kernel(s.adapter, s.carrier, k, walks=many, seed=1441, log=log, kernels=K); torch.cuda.synchronize(); seconds = time.time() - said[0]
MT.save(kernel, KEPT / "medium_kernel.pt", dict(walks=many, seed=1441, patches=s.carrier.NP, seconds=seconds)); say(f"{len(kernel.column) / 1e6:.1f} M entries, scattered out {[round(float(v), 4) for v in kernel.albedo.mean(0)]}, {seconds:.0f} s"); os._exit(0)
