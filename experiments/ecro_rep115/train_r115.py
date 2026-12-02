"""WL115 matched training (final weights only; no checkpoint selection).

U        (controlled fixture, CAR1) the WL114 M contract unchanged (train_r114.AMData / main statements: WL114 data, mixed-age
         synthesis, LOW + HIGH + TOTAL relMSE, Adam 2e-4 cosine to 1e-5, 20,000 steps, batch 16 x 128^2, fp16 autocast) with the
         nine surface slots = SCF-9 (data_r115). Seed of realization k = WL114 M_k's (114900001 + k): identical initial weights
         (identical stem shape) and the identical data stream (same generator calls; the mixed-age mask is equal by data_r115's
         check), so U_k and WL114 M_k differ only in the nine slots' contents (and the GPU execution noise of training).
U_LR3    the same contract on the LR3 data (data_lr3_r115), seeds 115900001 + k.
R3U_LR3  the WL105 R3 contract (train_r114 R3C statements) on the LR3 data with the coverage aux = SCF-9 at 8 x 8, seeds 115910001 + k.
check    (before final training; no weights saved) per realization k: initial-weight hash and the first-step loss of the
         M-fixed path (WL114 statements, WL114 data) must equal WL114 M_k's log (contract identity), and U_k's initial hash must
         equal M_k's.

python train_r115.py ARM REALIZATION [--iters N]       ARM in U, U_LR3, R3U_LR3
python train_r115.py check
"""
import argparse
import math
import time

import numpy as np
import torch

import common_r115 as C
import recon_r111 as RC
import recon_r114 as RP
import recon_r115 as RU
import train_r111 as T
import train_r114 as T4

D115 = C.OUT / "data"
DL3 = C.OUT / "lr3"


class UData(T4.AMData):
    """WL114 AMData with the nine surface slots replaced by SCF-9 (same values elsewhere, same mask, same generator calls)."""

    def __init__(self, tags, device):
        super().__init__(tags, device)
        sc = []
        for n in tags:
            with np.load(D115 / f"{n}_scf.npz") as z:
                sc.append(torch.from_numpy(z["scf"]))
        scf = torch.stack(sc).to(device)
        mixed_scf = scf[:, 1].float() < 1.0
        assert torch.equal(mixed_scf, self.mixed), "mixed-age mask identity"
        self.guides[:, 0:9] = scf


class LR3AMData(T4.AMData):
    """AMData statements on LR3 data (640 x 360): ladder, SCF-9 + normal + depth guides, material descriptor, target."""

    def __init__(self, tags, device):
        lad, gd, ds, tg = [], [], [], []
        for n in tags:
            with np.load(DL3 / f"{n}_ladder.npz") as z:
                lad.append(torch.from_numpy(z["comps"]))
            with np.load(DL3 / f"{n}_guides.npz") as z:
                gd.append(torch.from_numpy(np.concatenate([z["g4_scf"], z["g4_normal"], z["g4_depth"][None]], 0).astype(np.float16)))
                ds.append(torch.from_numpy(np.concatenate([z["g4_alb"], z["g4_alb_std"][None]], 0).astype(np.float16)))
            with np.load(DL3 / f"{n}_target.npz") as z:
                tg.append(torch.from_numpy(z["comp"].astype(np.float32)))
        self.ladder = torch.stack(lad)
        self.guides = torch.stack(gd).to(device)
        self.desc = torch.stack(ds).to(device)
        self.mixed = self.guides[:, 1].float() < 1.0
        self.target = torch.stack(tg).to(device)
        self.V = self.ladder.shape[0]
        self.H, self.W = self.target.shape[-2:]
        self.device = device
        self.gk, self.gr = T.gauss_kernel(16.0, device)


class LR3R3Data(T4.R3Data):
    def __init__(self, tags, device):
        nz, tg, ax = [], [], []
        for n in tags:
            with np.load(DL3 / f"{n}_r3.npz") as z:
                nz.append(torch.from_numpy(z["comps"]))
            with np.load(DL3 / f"{n}_target.npz") as z:
                tg.append(torch.from_numpy(z["comp"].astype(np.float32)))
            with np.load(DL3 / f"{n}_guides.npz") as z:
                ax.append(torch.from_numpy(np.concatenate([z["g8_scf"], z["g8_normal"], z["g8_depth"][None] / 5.0], 0).astype(np.float32)))
        self.noisy = torch.stack(nz).to(device, torch.float16)
        self.target = torch.stack(tg).to(device)
        self.aux = torch.stack(ax).to(device, torch.float16)
        self.V, self.S, self.R = self.noisy.shape[:3]
        self.H, self.W = self.target.shape[-2:]
        self.device = device


def lr3_names(cls):
    import views_r115 as VW
    V = VW.load("lr3")
    return [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == cls]


def check():
    """Contract identity of the M-fixed path and U's initialization against WL114's logs (no training, no weights).
    WL114 statement order: manual_seed -> dataset -> network; the dataset is built once (it consumes no global RNG: verified by
    the initial-weight hashes) and its nine slots are switched to SCF-9 for the U pass."""
    device = "cuda"
    tags = T4.names("train")
    out = {f"r{k}": {"seed": C.TRAIN_SEEDS["U"][k]} for k in range(6)}
    ds = T4.AMData(tags, device)
    cover = ds.guides[:, 0:9].clone()
    sc = []
    for n in tags:
        with np.load(D115 / f"{n}_scf.npz") as z:
            sc.append(torch.from_numpy(z["scf"]))
    scf = torch.stack(sc).to(device)
    assert torch.equal(scf[:, 1].float() < 1.0, ds.mixed)
    for arm in ("M", "U"):
        ds.guides[:, 0:9] = cover if arm == "M" else scf
        for k in range(6):
            seed_ = C.TRAIN_SEEDS["U"][k]
            rec = out[f"r{k}"]
            torch.manual_seed(seed_)
            net = RP.AMNet(1.0).to(device)
            rec[f"{arm}_init_sha256"] = C.array_sha(torch.cat([p.detach().flatten().cpu() for p in net.parameters()]).numpy())
            gen = torch.Generator().manual_seed(seed_)
            comps, tgts, feats = ds.batch_arm(gen, 16, 128, "M")
            loss = T.loss_fn(net, comps, tgts, feats)
            rec[f"{arm}_first_loss"] = float(loss.detach())
            rec[f"{arm}_batch_radiance_sha"] = C.array_sha(comps.cpu().numpy())
            rec[f"{arm}_batch_feats_sha"] = C.array_sha(feats.cpu().numpy())
    for k in range(6):
        rec = out[f"r{k}"]
        log114 = C.read(C.MODELS114 / f"M_r{k}_log.json")
        rec["wl114_M_init_sha256"] = log114["init_sha256"]
        rec["wl114_M_first_loss"] = log114["losses"][0][1]
        rec["M_init_equal"] = rec["M_init_sha256"] == log114["init_sha256"]
        rec["U_init_equal_M"] = rec["U_init_sha256"] == log114["init_sha256"]
        rec["M_first_loss_equal"] = rec["M_first_loss"] == log114["losses"][0][1]
        rec["same_radiance_batch"] = rec["M_batch_radiance_sha"] == rec["U_batch_radiance_sha"]
        rec["feats_differ"] = rec["M_batch_feats_sha"] != rec["U_batch_feats_sha"]
        print("CHECK", k, {x: rec[x] for x in ("M_init_equal", "U_init_equal_M", "M_first_loss_equal", "same_radiance_batch",
                                               "feats_differ")}, rec["M_first_loss"], rec["wl114_M_first_loss"], flush=True)
    C.write(C.OUT / "stageC" / "train_contract_check.json", out)


def main(arm, ri, iters):
    seed_ = C.TRAIN_SEEDS[arm][ri]
    torch.manual_seed(seed_)
    device = "cuda"
    if arm == "U":
        tags = T4.names("train")
        ds = UData(tags, device)
        net = RU.AMNet(1.0).to(device)
    elif arm == "U_LR3":
        tags = lr3_names("train")
        ds = LR3AMData(tags, device)
        net = RU.AMNet(1.0).to(device)
    else:
        import model105 as M
        M.FUSED = False
        tags = lr3_names("train")
        ds = LR3R3Data(tags, device)
        net = RU.r3_model().to(device)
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
        if arm == "R3U_LR3":
            import model105 as M
            comp, tgt, aux = ds.batch(gen, 16, 128)
            y, parts = net(comp, aux)
            loss = M.rel_mse(parts["low"], tgt[:, 0:3] + tgt[:, 3:6]) + M.rel_mse(parts["high"], tgt[:, 6:9])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        else:
            comps, tgts, feats = ds.batch_arm(gen, 16, 128, "M")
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
    del ds
    torch.cuda.empty_cache()
    net.eval()
    val = {}
    with torch.no_grad():
        for spp in (1, 4):
            num = den = 0.0
            if arm == "U":
                vt = T4.names("val")
            else:
                vt = lr3_names("val")
            for n in vt:
                if arm == "U":
                    with np.load(C.OUT114 / "data" / f"{n}_ladder.npz") as z:
                        comp = torch.from_numpy(z["comps"][int(math.log2(spp)), 0].astype(np.float32)).to(device)
                    with np.load(C.OUT114 / "data" / f"{n}_target.npz") as z:
                        t = torch.from_numpy(z["comp"]).to(device)
                    with np.load(C.OUT114 / "data" / f"{n}_guides.npz") as z:
                        g4 = {k[3:]: torch.from_numpy(z[k]).to(device) for k in z.files if k.startswith("g4_")}
                    with np.load(D115 / f"{n}_scf.npz") as z:
                        g4["scf"] = torch.from_numpy(z["scf"].astype(np.float32)).to(device)
                else:
                    with np.load(DL3 / f"{n}_ladder.npz") as z:
                        comp = torch.from_numpy(z["comps"][int(math.log2(spp)), 0].astype(np.float32)).to(device)
                    with np.load(DL3 / f"{n}_target.npz") as z:
                        t = torch.from_numpy(z["comp"]).to(device)
                    with np.load(DL3 / f"{n}_guides.npz") as z:
                        g4 = {k[3:]: torch.from_numpy(z[k].astype(np.float32)).to(device) for k in z.files if k.startswith("g4_") and k != "g4_keys"}
                        g8 = {k[3:]: torch.from_numpy(z[k].astype(np.float32)).to(device) for k in z.files if k.startswith("g8_")}
                if arm == "R3U_LR3":
                    lo, hi = RU.run_r3u(net, comp, spp, g8)
                else:
                    lo, hi = RU.run_u(net, comp[0:3] + comp[3:6], comp[6:9], spp, g4, fused=False)
                tt = t[0:3] + t[3:6] + t[6:9]
                num += float(((lo + hi) - tt).pow(2).mean())
                den += float(tt.pow(2).mean())
            val[f"spp{spp}"] = math.sqrt(num / den)
    logd["validation_rel_rmse_logged_only"] = val
    logd["code_sha256"] = {f.name: C.sha(f) for f in sorted(C.HERE.glob("*.py"))}
    logd["protocol_sha256"] = C.sha(C.PROTOCOL) if C.PROTOCOL.exists() else None
    C.write(out / f"{arm}_r{ri}_log.json", logd)
    print("TRAIN_COMPLETE", arm, ri, round(logd["seconds"]), val, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("U", "U_LR3", "R3U_LR3", "check"))
    ap.add_argument("ri", type=int, nargs="?", default=0)
    ap.add_argument("--iters", type=int, default=20000)
    a = ap.parse_args()
    if a.arm == "check":
        check()
    else:
        main(a.arm, a.ri, a.iters)
