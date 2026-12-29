"""train_reconstructor.py: WL155: trains a Reconstructor on the views of data.py.

    python train_reconstructor.py data_folder out.pt kind [steps]     kind: full, folded or light (coflo.rendering.reconstructor.Network); data_folder: several with a comma between them (worklog 155A)

It goes on from out.pt.part where it was stopped (COFLO155_SECONDS: how long a run may take). Views whose number ends in 9 are left out and looked at at the end alone. The loss is what PSNR sees, the squared difference of
the images as they are shown (white at 1, sRGB), and beside it a little of the difference of the logarithms of the two lights, so that light above white counts too. The last weights are taken; no choice among them."""

import ctypes
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from coflo.rendering.reconstructor import Network, Reconstructor, filter_by

CROP, BATCH, STEPS = 128, 12, 20000


def let_go():
    """Windows counts what was read of the views as this process's memory until somebody asks for it: give it back to the system's cache."""
    if os.name == "nt":
        ctypes.windll.kernel32.K32EmptyWorkingSet(ctypes.c_void_p(-1))


def shown(x):
    x = x.clamp(0, 1)
    return torch.where(x <= .0031308, 12.92 * x, 1.055 * x.clamp_min(.0031308) ** (1 / 2.4) - .055)


def loss_of(net, told, light, clean):
    with torch.autocast("cuda", dtype=torch.float16):
        weights = net(told)
    low, high = filter_by(light[:, :3], light[:, 3:], weights)
    a, b = clean[:, :3], clean[:, 3:]
    return 20 * (shown(low + high) - shown(a + b)).square().mean() + .05 * ((torch.log1p(low) - torch.log1p(a)).abs().mean() + (torch.log1p(high) - torch.log1p(b)).abs().mean()), low + high


class Views:
    def __init__(self, folder, held_out=False):
        files = [p.parent for f in str(folder).split(",") for p in sorted(Path(f).glob("[0-9]*/clean.npy")) if (p.parent.name[-1] == "9") == held_out]
        self.rows, self.spps = [{p.stem: np.load(p, mmap_mode="r") for p in f.glob("*.npy")} for f in files], (1, 2, 4)      # (half precision; on the disk, the system keeps what it can)
        print(len(files), "views" + (" held out" if held_out else ""), f"{sum(x.nbytes for r in self.rows for x in r.values()) / 1e9:.1f} GB on the disk", flush=True)

    def batch(self, rng, n=BATCH, crop=CROP):
        out = [], [], []
        for _ in range(n):
            r, s = self.rows[rng.integers(len(self.rows))], self.spps[rng.integers(3)]
            H, W = r["clean"].shape[:2]
            y, x = 2 * int(rng.integers((H - crop) // 2 + 1)), 2 * int(rng.integers((W - crop) // 2 + 1))
            for o, k in zip(out, (f"told_{s}", f"light_{s}", "clean")):
                o.append(r[k][y:y + crop, x:x + crop])
        return [torch.from_numpy(np.stack(o)) for o in out]

    def batches(self, first, last, ahead=12):
        """The batches of the steps first .. last - 1 (each hangs on its number alone), prepared by a few threads."""
        pool, line = ThreadPoolExecutor(6), deque()
        for i in range(first, last + ahead):
            if i < last:
                line.append(pool.submit(lambda i=i: self.batch(np.random.default_rng((155, i)))))
            if i >= first + ahead:
                yield [x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().contiguous() for x in line.popleft().result()]


def main(folder, out, kind, steps):
    torch.manual_seed(155)
    torch.backends.cudnn.benchmark = True
    data, net = Views(folder), Network(kind).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * (.01 + .99 * .5 * (1 + math.cos(math.pi * min(1, i / steps)))))
    scale, first, part, log, spent = torch.amp.GradScaler("cuda"), 0, Path(str(out) + ".part"), [], 0.
    if part.exists():
        kept = torch.load(part, map_location="cuda", weights_only=True)
        net.load_state_dict(kept["net"]), opt.load_state_dict(kept["opt"]), plan.load_state_dict(kept["plan"]), scale.load_state_dict(kept["scale"])
        first, log, spent = kept["step"], kept["log"], kept["seconds"]
    t0, until, mean = time.time(), float(os.environ.get("COFLO155_SECONDS", 130)), 0.
    for i, batch in enumerate(data.batches(first, steps), first):
        loss, _ = loss_of(net, *batch)
        opt.zero_grad(set_to_none=True)
        scale.scale(loss).backward()
        scale.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scale.step(opt), scale.update(), plan.step()
        mean = mean + loss.detach()
        if (i + 1) % 50 == 0:
            let_go()
        if (i + 1) % 250 == 0:
            log.append((i + 1, float(mean) / 250))
            mean = 0.
            print(f"{kind} step {i + 1}: {log[-1][1]:.5f}, {(time.time() - t0) / (i + 1 - first) * 1e3:.1f} ms a step", flush=True)
            if time.time() - t0 > until and i + 1 < steps:
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), scale=scale.state_dict(), step=i + 1, log=log, seconds=spent + time.time() - t0), part)
                print("to be continued at", i + 1, flush=True)
                os._exit(0)                                             # (the threads have batches in hand)
    Reconstructor.save(net, out, steps=steps, log=log, seconds=spent + time.time() - t0)
    part.unlink(missing_ok=True)
    net = net.eval()
    for held in (Views(f, held_out=True) for f in folder.split(",")):
        for s in held.spps:
            e = []
            for r in held.rows:
                told, light, clean = (torch.from_numpy(np.array(r[k])).cuda().permute(2, 0, 1)[None].float() for k in (f"told_{s}", f"light_{s}", "clean"))
                with torch.no_grad():
                    made, want = loss_of(net, told, light, clean)[1], clean[:, :3] + clean[:, 3:]
                e.append([float(-10 * torch.log10((shown(x) - shown(want)).square().mean())) for x in (light[:, :3] + light[:, 3:], made)])
            print(f"held-out views, {s} samples: {np.mean(e, 0)[0]:.2f} -> {np.mean(e, 0)[1]:.2f} dB against the same state without noise", flush=True)
    print("done", kind, steps, f"steps, {spent + time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else STEPS)
