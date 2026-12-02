"""WL114 matched training on the current-renderer data (data_r114). Final weights only (no checkpoint selection).

A / M (WL111A / WL112 training contract, unchanged statements): ladder radiance with WL111's mixed-age input synthesis
(train_r111.Data.age_exponent; spp distribution 1-32), LOW + HIGH + TOTAL relMSE (train_r111.loss_fn), Adam 2e-4 cosine to
1e-5, 20,000 steps, batch 16 x 128^2, fp16 autocast. One seed per realization is shared by A and M: identical initial
weights (identical stem shape) and identical data stream (the generator calls do not depend on the arm); only the 4
descriptor slots differ (A: 0; M: material descriptor of the same pixels).
R3C (WL105 R3 contract, train105 statements): spp 4 / 16 / 32 x 4 replicates, 8 x 8 guides + log2(spp) / 5, loss
relMSE(LOW') + relMSE(HIGH'), Adam 2e-4 cosine to 1e-5, 20,000 steps, batch 16 x 128^2, fp32.

python train_r114.py ARM REALIZATION [--iters N]     ARM in A, M, R3C; REALIZATION 0..5
  -> OUT/models/<ARM>_r<k>.pt + _log.json
"""
import argparse
import math
import os
import time

import numpy as np
import torch

import common_r114 as C
import recon_r111 as RC
import recon_r114 as RP
import train_r111 as T
import views_r114 as VW

D = C.OUT / "data"


def names(cls):
    V = VW.load()
    return [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == cls]


class AMData(T.Data):
    def __init__(self, tags, device):
        lad, gd, ds, tg = [], [], [], []
        for n in tags:
            with np.load(D / f"{n}_ladder.npz") as z:
                lad.append(torch.from_numpy(z["comps"]))
            with np.load(D / f"{n}_guides.npz") as z:
                gd.append(torch.from_numpy(np.concatenate([z["g4_cover"], z["g4_normal"], z["g4_depth"][None]], 0)
                                           .astype(np.float16)))
                ds.append(torch.from_numpy(np.concatenate([z["g4_alb"], z["g4_alb_std"][None]], 0).astype(np.float16)))
            with np.load(D / f"{n}_target.npz") as z:
                tg.append(torch.from_numpy(z["comp"].astype(np.float32)))
        # execution choice (no numerical change): the fp16 ladder stays in host memory and each crop is copied to the device
        # before the gather (same values, same generator calls), so that three trainings fit beside the reference job.
        # Execution fix 1 (2026-12-02, before any final model): pageable instead of pinned host memory; a second and third
        # process could not pin 4.5 GB under WDDM (CUDA OOM at pin_memory; runs aborted at data loading, logs kept)
        self.ladder = torch.stack(lad)                        # (V, 12, 2, 9, H, W) fp16, host
        self.guides = torch.stack(gd).to(device)              # (V, 13, H, W)
        self.desc = torch.stack(ds).to(device)                # (V, 4, H, W)
        self.mixed = (self.guides[:, :9].float().amax(1) < 1.0)
        self.target = torch.stack(tg).to(device)
        self.V = self.ladder.shape[0]
        self.H, self.W = self.target.shape[-2:]
        self.device = device
        self.gk, self.gr = T.gauss_kernel(16.0, device)

    def batch_arm(self, gen, n, crop, arm):
        """train_r111.Data.batch statements (same generator calls) + the descriptor slots of `arm`."""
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
            stack = self.ladder[v, :, rep, :, ys, xs].to(self.device)
            comp = torch.gather(stack, 0, level[None, None].expand(1, 9, crop, crop))[0].float()
            comps.append(comp)
            ess = (2.0 ** level.float())[None]
            g = self.guides[v, :, ys, xs].float()
            dd = self.desc[v, :, ys, xs].float()
            low, high = comp[0:3] + comp[3:6], comp[6:9]
            d = RP.descriptors(arm, dd[None, 0:3], dd[None, 3:4])
            feats.append(RP.features(low[None], high[None], g[None, 0:9], g[None, 9:12], g[None, 12:13], ess[None], d)[0])
            tgts.append(self.target[v, :, ys, xs])
        return torch.stack(comps), torch.stack(tgts), torch.stack(feats)


class R3Data:
    """train105 TrainSet statements on the WL114 R3 frames (spp 4 / 16 / 32 x 4 replicates) and 8 x 8 guides."""
    SPPS = (4, 16, 32)

    def __init__(self, tags, device):
        nz, tg, ax = [], [], []
        for n in tags:
            with np.load(D / f"{n}_r3.npz") as z:
                nz.append(torch.from_numpy(z["comps"]))
            with np.load(D / f"{n}_target.npz") as z:
                tg.append(torch.from_numpy(z["comp"].astype(np.float32)))
            with np.load(D / f"{n}_guides.npz") as z:
                ax.append(torch.from_numpy(np.concatenate([z["g8_cover"], z["g8_normal"], z["g8_depth"][None] / 5.0], 0)
                                           .astype(np.float32)))
        self.noisy = torch.stack(nz).to(device, torch.float16)
        self.target = torch.stack(tg).to(device)
        self.aux = torch.stack(ax).to(device, torch.float16)
        self.V, self.S, self.R = self.noisy.shape[:3]
        self.H, self.W = self.target.shape[-2:]
        self.device = device

    def batch(self, gen, n, crop):
        v = torch.randint(0, self.V, (n,), generator=gen)
        s = torch.randint(0, self.S, (n,), generator=gen)
        r = torch.randint(0, self.R, (n,), generator=gen)
        y0 = torch.randint(0, self.H - crop + 1, (n,), generator=gen)
        x0 = torch.randint(0, self.W - crop + 1, (n,), generator=gen)
        comp, tgt, aux = [], [], []
        for i in range(n):
            ys, xs = slice(int(y0[i]), int(y0[i]) + crop), slice(int(x0[i]), int(x0[i]) + crop)
            comp.append(self.noisy[v[i], s[i], r[i], :, ys, xs].float())
            tgt.append(self.target[v[i], :, ys, xs])
            spp = self.SPPS[int(s[i])]
            a = self.aux[v[i], :, ys, xs].float()
            aux.append(torch.cat([a, torch.full((1, crop, crop), np.log2(spp) / 5.0, device=self.device)], 0))
        return torch.stack(comp), torch.stack(tgt), torch.stack(aux)


def main(arm, ri, iters):
    seed_ = C.TRAIN_SEEDS["R3C" if arm == "R3C" else "AM"][ri]
    torch.manual_seed(seed_)
    device = "cuda"
    tags = names("train")
    if arm == "R3C":
        import model105 as M
        M.FUSED = False
        ds = R3Data(tags, device)
        net = RP.r3_model().to(device)
    else:
        ds = AMData(tags, device)
        net = RP.AMNet(1.0).to(device)
    init_sha = C.array_sha(torch.cat([p.detach().flatten().cpu() for p in net.parameters()]).numpy())
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    gen = torch.Generator().manual_seed(seed_)
    out = C.MODELS
    out.mkdir(parents=True, exist_ok=True)
    logd = {"arm": arm, "realization": ri, "seed": seed_, "device": torch.cuda.get_device_name(0),
            "params": sum(p.numel() for p in net.parameters()), "init_sha256": init_sha, "iters": iters, "losses": [],
            "train_views": tags, "nonfinite_steps": 0}
    t0 = time.perf_counter()
    for it in range(iters):
        if arm == "R3C":
            comp, tgt, aux = ds.batch(gen, 16, 128)
            y, parts = net(comp, aux)
            import model105 as M
            loss = M.rel_mse(parts["low"], tgt[:, 0:3] + tgt[:, 3:6]) + M.rel_mse(parts["high"], tgt[:, 6:9])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        else:
            comps, tgts, feats = ds.batch_arm(gen, 16, 128, arm)
            loss = T.loss_fn(net, comps, tgts, feats)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if not math.isfinite(float(loss.detach())):
            logd["nonfinite_steps"] += 1
        if it % 100 == 0:
            logd["losses"].append([it, float(loss.detach())])
            if it % 2000 == 0:
                print(arm, ri, "iter", it, float(loss.detach()), round(time.perf_counter() - t0, 1), flush=True)
    logd["seconds"] = time.perf_counter() - t0
    wpath = out / f"{arm}_r{ri}.pt"
    torch.save(net.state_dict(), wpath)
    logd["weights_sha256"] = C.sha(wpath)
    # validation (logged only; selects nothing): cold frames at 1 / 4 spp on the WL105 validation cameras
    del ds
    torch.cuda.empty_cache()
    net.eval()
    val = {}
    with torch.no_grad():
        for spp in (1, 4):
            num = den = 0.0
            for n in names("val"):
                with np.load(D / f"{n}_ladder.npz") as z:
                    comp = torch.from_numpy(z["comps"][int(math.log2(spp)), 0].astype(np.float32)).to(device)
                with np.load(D / f"{n}_target.npz") as z:
                    t = torch.from_numpy(z["comp"]).to(device)
                with np.load(D / f"{n}_guides.npz") as z:
                    g4 = {k[3:]: torch.from_numpy(z[k]).to(device) for k in z.files if k.startswith("g4_")}
                    g8 = {k[3:]: torch.from_numpy(z[k]).to(device) for k in z.files if k.startswith("g8_")}
                if arm == "R3C":
                    lo, hi = RP.run_r3(net, comp, spp, g8)
                else:
                    lo, hi = RP.run_am(net, arm, comp[0:3] + comp[3:6], comp[6:9], spp, g4, fused=False)
                tt = t[0:3] + t[3:6] + t[6:9]
                num += float(((lo + hi) - tt).pow(2).mean())
                den += float(tt.pow(2).mean())
            val[f"spp{spp}"] = math.sqrt(num / den)
    logd["validation_rel_rmse_logged_only"] = val
    logd["data_manifest_sha256"] = C.sha(D / "data_manifest.json") if (D / "data_manifest.json").exists() else None
    logd["code_sha256"] = {f.name: C.sha(f) for f in sorted(C.HERE.glob("*.py"))}
    logd["protocol_sha256"] = C.sha(C.PROTOCOL) if C.PROTOCOL.exists() else None
    C.write(out / f"{arm}_r{ri}_log.json", logd)
    print("TRAIN_COMPLETE", arm, ri, round(logd["seconds"]), val, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("A", "M", "R3C"))
    ap.add_argument("ri", type=int)
    ap.add_argument("--iters", type=int, default=20000)
    a = ap.parse_args()
    main(a.arm, a.ri, a.iters)
