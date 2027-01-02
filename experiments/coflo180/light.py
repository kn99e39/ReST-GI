"""light.py SCENE OUT.npz [COUNT]: worklog 180 (A7): over the 1,500 placements of a scene's training records (results/coflo140e/from69/light/<scene>/many): per patch the mean and the spread of its target flux, and
the share of the placements in which it is among the patches that hold 95 % of the record's light (the set that every step of the training compares: coflo.training.global_training.StepShares, bright = 0.95; the
order and the count are taken as it takes them). CPU only; one record at a time."""
import sys, time
import numpy as np, torch
which, out, count = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1500
R = f"C:/Projects/ReST-GI/results/coflo140e/from69/light/{which}/many/"
s1 = s2 = bright = None; sizes, t0 = [], time.time()
for i in range(count):
    d = torch.load(R + f"{i}.pt", map_location="cpu", weights_only=False)
    light = (d["bins"].double() * d["unit"]).sum((1, 2))               # [P]: as StepShares takes it (record.bins()[0].double().sum((1, 2)))
    order = torch.argsort(light, descending=True, stable=True); held = torch.cumsum(light[order], 0)
    n = min(int((held < .95 * held[-1]).sum()) + 1, len(order)); on = torch.zeros(len(light)); on[order[:n]] = 1
    if s1 is None: s1, s2, bright = torch.zeros_like(light), torch.zeros_like(light), torch.zeros(len(light))
    s1 += light; s2 += light ** 2; bright += on; sizes.append(n)
    if i % 250 == 0: print(f"{i} of {count}: the bright set holds {n} of {len(light)} patches, {time.time() - t0:.0f} s", flush=True)
mean = s1 / count; spread = (s2 / count - mean ** 2).clamp_min(0).sqrt()
np.savez(out, mean=mean.numpy(), spread=spread.numpy(), bright=(bright / count).numpy(), sizes=np.array(sizes), count=count)
print(f"end: {count} records, bright set {np.mean(sizes):.0f} patches in the mean ({np.min(sizes)} to {np.max(sizes)}); always bright {int((bright == count).sum())}, never {int((bright == 0).sum())} of {len(mean)}", flush=True)
