"""WL112 matched training (WL111A training contract: WL111 ladder radiance, WL105 targets, mixed-age input synthesis,
spp distribution, LOW + HIGH + TOTAL relMSE, Adam 2e-4 cosine to 1e-5, 20,000 steps, batch 16 x 128^2, final weights).

Only the descriptor slots differ between arms (recon_r112). One seed per realization is shared by every arm of that
realization: identical initial weights (the stem has the same shape in every arm) and an identical data stream (the
generator calls do not depend on the arm). Descriptors of a pixel come from the same ladder level (same samples) as its
radiance.

python train_r112.py ARM SEED TAG      -> OUT/models/<TAG>_<ARM>.pt + _log.json
"""
import argparse
import math
import os
import time

import numpy as np
import torch

import common_r112 as K
import recon_r111 as RC
import recon_r112 as RP
import train_r111 as T

C = K.C


class Data(T.Data):
    """WL111's Data (ladder, guides, targets on the GPU) + per-level G1 and per-view R1 / R1p."""

    def __init__(self, names, device):
        data = K.A.WL111_EVID / "data"
        lad, gd, tg, g1, r1 = [], [], [], [], []
        for n in names:
            with np.load(data / "ladder" / f"{n}.npz") as z:
                lad.append(torch.from_numpy(z["comps"]))
            with np.load(data / "ladder" / f"{n}_guides.npz") as z:
                gd.append(torch.from_numpy(np.concatenate([z["cover"], z["normal"], z["depth"][None]], 0).astype(np.float16)))
            with np.load(C.D105 / "train" / n / "target.npz") as z:
                tg.append(torch.from_numpy(z["comp"].astype(np.float32)))
            with np.load(K.OUT / "ladder" / f"{n}_g1.npz") as z:
                g1.append(torch.from_numpy(z["g1"]))
            with np.load(K.OUT / "ladder" / f"{n}_r1.npz") as z, np.load(K.OUT / "ladder" / f"{n}_rq.npz") as zq:
                r1.append(torch.from_numpy(np.concatenate([z["r1"], zq["rq"], z["r1p"], zq["rqp"]], 0).astype(np.float32)))
        self.ladder = torch.stack(lad).to(device)
        self.guides = torch.stack(gd).to(device)
        self.mixed = (self.guides[:, :9].float().amax(1) < 1.0)
        self.target = torch.stack(tg).to(device)
        self.g1 = torch.stack(g1).to(device)                 # (V, 12, 2, 2, H, W) fp16
        self.r1 = torch.stack(r1).to(device)                 # (V, 12, H, W): r1, rq, r1p, rqp
        self.V = self.ladder.shape[0]
        self.H, self.W = self.target.shape[-2:]
        self.device = device
        self.gk, self.gr = T.gauss_kernel(16.0, device)

    def batch_arm(self, gen, n, crop, arm):
        """WL111 Data.batch statements (same generator calls) + the descriptor slots of `arm`."""
        comps, tgts, feats = [], [], []
        spps = list(T.SPP_P)
        probs = torch.tensor([T.SPP_P[s] for s in spps])
        for _ in range(n):
            v = int(torch.randint(0, self.V, (), generator=gen))
            s = spps[int(torch.multinomial(probs, 1, generator=gen))]
            rep = int(torch.randint(0, 2, (), generator=gen))
            y0 = int(torch.randint(0, self.H - crop + 1, (), generator=gen))
            x0 = int(torch.randint(0, self.W - crop + 1, (), generator=gen))
            ys, xs = slice(y0, y0 + crop), slice(x0, x0 + crop)
            u = self.age_exponent(gen, crop, self.mixed[v, ys, xs])
            level = (u + math.log2(s)).clamp(max=T.LEVELS - 1).long()
            stack = self.ladder[v, :, rep, :, ys, xs]
            comp = torch.gather(stack, 0, level[None, None].expand(1, 9, crop, crop))[0].float()
            gst = self.g1[v, :, rep, :, ys, xs]
            g1 = torch.gather(gst, 0, level[None, None].expand(1, 2, crop, crop))[0].float()
            comps.append(comp)
            ess = (2.0 ** level.float())[None]
            g = self.guides[v, :, ys, xs].float()
            low, high = comp[0:3] + comp[3:6], comp[6:9]
            rr = self.r1[v, :, ys, xs]
            d = RP.descriptors(arm, g1[None], rr[None, 0:3], rr[None, 3:6], rr[None, 6:9], rr[None, 9:12])
            feats.append(RP.features(low[None], high[None], g[None, 0:9], g[None, 9:12], g[None, 12:13], ess[None], d)[0])
            tgts.append(self.target[v, :, ys, xs])
        return torch.stack(comps), torch.stack(tgts), torch.stack(feats)


def main(arm, seed_, tag, iters=None):
    torch.manual_seed(seed_)
    device = "cuda"
    data = K.A.WL111_EVID / "data"
    names = sorted(p.stem for p in (data / "ladder").glob("T*.npz") if not p.stem.endswith("_guides"))
    ds = Data(names, device)
    net = RP.RepNet(1.0).to(device)
    init_sha = C.array_sha(torch.cat([p.detach().flatten().cpu() for p in net.parameters()]).numpy())
    iters = iters or int(os.environ.get("REP112_ITERS", 20000))
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator().manual_seed(seed_)
    out = K.OUT / "models"
    out.mkdir(parents=True, exist_ok=True)
    logd = {"arm": arm, "tag": tag, "seed": seed_, "device": torch.cuda.get_device_name(0), "params": RC.n_params(net),
            "init_sha256": init_sha, "iters": iters, "losses": [], "train_views": names}
    t0 = time.perf_counter()
    for it in range(iters):
        comps, tgts, feats = ds.batch_arm(gen, 16, 128, arm)
        loss = T.loss_fn(net, comps, tgts, feats)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % 100 == 0:
            logd["losses"].append([it, float(loss)])
            if it % 2000 == 0:
                print(tag, arm, "iter", it, float(loss), round(time.perf_counter() - t0, 1), flush=True)
    logd["seconds"] = time.perf_counter() - t0
    wpath = out / f"{tag}_{arm}.pt"
    torch.save(net.state_dict(), wpath)
    logd["weights_sha256"] = C.sha(wpath)
    logd["code_sha256"] = {f.name: C.sha(f) for f in sorted(K.HERE.glob("*.py"))}
    C.write(out / f"{tag}_{arm}_log.json", logd)
    print("TRAIN_COMPLETE", tag, arm, round(logd["seconds"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=RP.ARMS)
    ap.add_argument("seed", type=int)
    ap.add_argument("tag")
    ap.add_argument("--iters", type=int, default=None, help="smoke only")
    a = ap.parse_args()
    main(a.arm, a.seed, a.tag, a.iters)
