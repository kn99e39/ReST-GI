"""WL116 matched training of the TCK arms (final weights only; no checkpoint selection).

Arms (recon_r116.ARMS): refined component-semantic G = (edir,), T = (edir, R1), D = (edir, R1D); first candidate T1 = (R1,),
G1 = (edir,), D1 = (R1D,) (Stage E record); suffix _LR3 for the LR3 practical scene. The training contract is WL115 U's unchanged (WL114 / WL115 data, mixed-age synthesis, LOW + HIGH + TOTAL
relMSE, Adam 2e-4 cosine to 1e-5, 20,000 steps, batch 16 x 128^2, fp16 autocast); the seed of realization k is U_k's
(SSS 114900001 + k, LR3 115900001 + k): the AMNet part of TNet starts from U_k's initial weights exactly (extra modules under a
forked RNG, zero weights) and every batch draws the identical generator calls (train_r114.AMData.batch_arm statements, with the
crop's descriptor field added), so T_k / G_k / D_k are paired with WL115's U_k (and with each other) and differ only in X.

python train_r116.py ARM REALIZATION [--iters N] [--tag SUFFIX]       ARM in T, G, D, T1, G1, D1 (+ _LR3)
python train_r116.py check                                              init / first-batch identity against WL115 U_k (no weights)
"""
import argparse
import math
import time

import numpy as np
import torch

import common_r116 as C
import recon_r111 as RC
import recon_r114 as RP
import recon_r116 as R6
import train_r111 as T
import train_r114 as T4
import train_r115 as T5

DX = C.OUT / "data"
SEEDS = {"sss": C.C5.TRAIN_SEEDS["U"], "lr3": C.C5.TRAIN_SEEDS["U_LR3"]}


class XMixin:
    """Adds the TCK descriptor field X of every view (DX/<tag>_x.npz) to a WL115 data set."""

    def load_x(self, tags, xnames):
        f, mu, sg, va = [], [], [], []
        for n in tags:
            with np.load(DX / f"{n}_x.npz") as z:
                f.append(torch.from_numpy(np.concatenate([z[f"{x}_feat"] for x in xnames], 0)))
                mu.append(torch.from_numpy(np.stack([z[f"{x}_mu"] for x in xnames])))
                sg.append(torch.from_numpy(np.stack([z[f"{x}_sig"] for x in xnames])))
                va.append(torch.from_numpy(np.stack([z[f"{x}_valid"] for x in xnames])))
        self.nrel = len(xnames)
        self.xfeat = torch.stack(f).to(self.device)                          # (V,4R,H,W) fp16
        self.xmu = torch.stack(mu).to(self.device)                           # (V,R,H,W) fp32
        self.xsig = torch.stack(sg).to(self.device)
        self.xval = torch.stack(va).to(self.device)

    def batch_x(self, gen, n, crop):
        """train_r114.AMData.batch_arm(gen, n, crop, 'M') statements (identical generator calls) + the crop's X field."""
        comps, tgts, feats, rel = [], [], [], []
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
            d = RP.descriptors("M", dd[None, 0:3], dd[None, 3:4])
            base = RP.features(low[None], high[None], g[None, 0:9], g[None, 9:12], g[None, 12:13], ess[None], d)[0]
            feats.append(torch.cat([base, self.xfeat[v, :, ys, xs].float()], 0))
            rel.append(torch.cat([self.xmu[v, :, ys, xs].float(), self.xsig[v, :, ys, xs].float(), self.xval[v, :, ys, xs].float()], 0))
            tgts.append(self.target[v, :, ys, xs])
        return torch.stack(comps), torch.stack(tgts), torch.stack(feats), torch.stack(rel)


class XData(XMixin, T5.UData):
    def __init__(self, tags, device, xname):
        super().__init__(tags, device)
        self.load_x(tags, xname)


class XLR3Data(XMixin, T5.LR3AMData):
    def __init__(self, tags, device, xname):
        super().__init__(tags, device)
        self.load_x(tags, xname)


def loss_t(net, comps, tgts, feats, rel):
    with torch.autocast("cuda", dtype=torch.float16):
        logits, beta = net(feats)
    R = rel.shape[1] // 3
    lg = R6.modulate(logits, beta.float(), rel[:, 0:R], rel[:, R:2 * R], rel[:, 2 * R:3 * R])
    low, high = comps[:, 0:3] + comps[:, 3:6], comps[:, 6:9]
    lo, hi = RC.spatial_ref(low, high, lg)
    tl, th = tgts[:, 0:3] + tgts[:, 3:6], tgts[:, 6:9]
    return RC.rel_mse(lo, tl) + RC.rel_mse(hi, th) + RC.rel_mse(lo + hi, tl + th), beta


def scene_of(arm):
    return "lr3" if arm.endswith("_LR3") else "sss"


def dataset(arm, device):
    xnames = R6.descs_of(arm)
    if scene_of(arm) == "sss":
        tags = T4.names("train")
        return XData(tags, device, xnames), tags
    tags = T5.lr3_names("train")
    return XLR3Data(tags, device, xnames), tags


def check():
    """Per realization k and scene: TNet's AMNet-part initial hash = WL115 U_k's logged init hash; the first batch's radiance
    equals the U path's (same generator calls); the first loss of TNet at initialization vs U's logged first loss."""
    device = "cuda"
    out = {}
    for scene, arm in (("sss", "T"), ("lr3", "T_LR3")):
        ds, tags = dataset(arm, device)
        for k in range(6):
            seed_ = SEEDS[scene][k]
            torch.manual_seed(seed_)
            net = R6.TNet(ds.nrel).to(device)
            h = C.array_sha(torch.cat([p.detach().flatten().cpu() for p in R6.base_params(net)]).numpy())
            ulog = C.read(C.MODELS115 / f"{'U' if scene == 'sss' else 'U_LR3'}_r{k}_log.json")
            gen = torch.Generator().manual_seed(seed_)
            comps, tgts, feats, rel = ds.batch_x(gen, 16, 128)
            gen2 = torch.Generator().manual_seed(seed_)
            c2, t2, f2 = ds.batch_arm(gen2, 16, 128, "M")
            loss, beta = loss_t(net, comps, tgts, feats, rel)
            rec = {"seed": seed_, "base_init_sha256": h, "u_init_sha256": ulog["init_sha256"], "init_equal": h == ulog["init_sha256"],
                   "same_radiance_batch": bool(torch.equal(comps, c2)), "same_base_feats": bool(torch.equal(feats[:, :RP.CIN], f2)),
                   "first_loss_t": float(loss.detach()), "first_loss_u_logged": ulog["losses"][0][1],
                   "beta_init_max": float(beta.max()), "params_total": sum(p.numel() for p in net.parameters()),
                   "params_base": sum(p.numel() for p in R6.base_params(net))}
            rec["first_loss_rel_diff"] = abs(rec["first_loss_t"] - rec["first_loss_u_logged"]) / rec["first_loss_u_logged"]
            out[f"{scene}_r{k}"] = rec
            print("CHECK", scene, k, {x: rec[x] for x in ("init_equal", "same_radiance_batch", "same_base_feats", "first_loss_rel_diff",
                                                         "beta_init_max")}, flush=True)
        del ds
        torch.cuda.empty_cache()
    C.write(C.OUT / "stageD" / "train_contract_check.json", out)


def main(arm, ri, iters, tag):
    scene = scene_of(arm)
    seed_ = SEEDS[scene][ri]
    torch.manual_seed(seed_)
    device = "cuda"
    ds, tags = dataset(arm, device)
    net = R6.TNet(ds.nrel).to(device)
    init_sha = C.array_sha(torch.cat([p.detach().flatten().cpu() for p in R6.base_params(net)]).numpy())
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    gen = torch.Generator().manual_seed(seed_)
    out = C.MODELS
    out.mkdir(parents=True, exist_ok=True)
    name = f"{arm}{tag}_r{ri}"
    logd = {"arm": arm, "realization": ri, "seed": seed_, "descriptors": list(R6.descs_of(arm)), "device": torch.cuda.get_device_name(0),
            "params": sum(p.numel() for p in net.parameters()), "params_base": sum(p.numel() for p in R6.base_params(net)),
            "base_init_sha256": init_sha, "iters": iters, "losses": [], "beta_mean": [], "train_views": tags, "nonfinite_steps": 0}
    t0 = time.perf_counter()
    for it in range(iters):
        comps, tgts, feats, rel = ds.batch_x(gen, 16, 128)
        loss, beta = loss_t(net, comps, tgts, feats, rel)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if not math.isfinite(float(loss.detach())):
            logd["nonfinite_steps"] += 1
        if it % 100 == 0:
            logd["losses"].append([it, float(loss.detach())])
            logd["beta_mean"].append([it] + [float(x) for x in beta.detach().mean((0, 2, 3))])
            if it % 2000 == 0:
                print(name, "iter", it, float(loss.detach()), [round(float(x), 3) for x in beta.detach().mean((0, 2, 3))],
                      round(time.perf_counter() - t0, 1), flush=True)
    logd["seconds"] = time.perf_counter() - t0
    wpath = out / f"{name}.pt"
    torch.save(net.state_dict(), wpath)
    logd["weights_sha256"] = C.sha(wpath)
    logd["code_sha256"] = {f.name: C.sha(f) for f in sorted(C.HERE.glob("*.py"))}
    logd["protocol_sha256"] = C.sha(C.PROTOCOL) if C.PROTOCOL.exists() else None
    C.write(out / f"{name}_log.json", logd)
    print("TRAIN_COMPLETE", name, round(logd["seconds"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=tuple(a + s for a in ("T", "G", "D", "T1", "G1", "D1") for s in ("", "_LR3")) + ("check",))
    ap.add_argument("ri", type=int, nargs="?", default=0)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.arm == "check":
        check()
    else:
        main(a.arm, a.ri, a.iters, a.tag)
