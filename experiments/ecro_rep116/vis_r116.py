"""WL116 reviewer visualization data (after final training; descriptive; never used for a decision or for tuning).

For a few views (SSS: sealed116 Y00, Y06, edited E_geo1, development F1_W0; LR3: final116 LG00, LG03) and realization 0 of U / G /
T / D (+ M-fixed on SSS): the reference, one noisy 4-spp input, the mean / std of each arm's TOTAL over 8 replicates (bias and
noise maps), T's learned beta per (relation, pass, component), the relation maps logA at the d = 2 right-hand tap for the edir
and R1 relations, the descriptor fields (mu of R1 / edir), the representation addresses (cell / bin) and the transport_boundary
mask, and the actual composed adaptive kernels (LOW and HIGH; the exact Jacobian of the three a-trous passes with the predicted
kernels held fixed) of U and T at four transport-boundary pixels.
-> OUT/vis/<scene>_<tag>.npz

python vis_r116.py --scene sss|lr3
"""
import argparse

import numpy as np
import torch

import common_r116 as C
import eval_r116 as E
import recon_r111 as RC
import recon_r115 as RU
import recon_r116 as R6
import roi_r116 as RO

VIEWS = {"sss": ("Y00", "Y06", "E_geo1", "F1_W0"), "lr3": ("LG00", "LG03")}
REPS = 8
SPP = 4


def logits_of(net, kind, low, high, g4, xs):
    H, W = low.shape[-2:]
    ess = torch.full((1, 1, H, W), float(SPP), device="cuda")
    d = RU.desc_m(g4["alb"][None], g4["alb_std"][None, None])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        if kind == "U":
            x = RU.features_u(low[None], high[None], g4["scf"][None], g4["normal"][None], g4["depth"][None, None], ess, d)
            return net(x.contiguous(memory_format=torch.channels_last)).float(), None
        x = R6.features_t(low[None], high[None], g4["scf"][None], g4["normal"][None], g4["depth"][None, None], ess, d, xs["feat"][None])
        lg, beta = net(x.contiguous(memory_format=torch.channels_last))
    return R6.modulate(lg, beta.float(), xs["mu"][None].float(), xs["sig"][None].float(), xs["valid"][None].float()), beta.float()


def kernels(lg, low, high, pix, r=16):
    """composed effective kernels (LOW, HIGH) of pixels pix [(y, x)] for fixed logits: d out[p] / d in, a (2r+1)^2 window."""
    out = []
    for (y, x) in pix:
        res = []
        for ci, img in enumerate((low, high)):
            inp = img[None].clone().requires_grad_(True)
            other = (high if ci == 0 else low)[None]
            lo, hi = RC.spatial_ref(inp if ci == 0 else other, other if ci == 0 else inp, lg.detach())
            o = lo if ci == 0 else hi
            g, = torch.autograd.grad(o[0, :, y, x].sum(), inp)
            w = g[0].mean(0)                            # the three colour channels share one kernel
            H, W = w.shape
            win = torch.zeros(2 * r + 1, 2 * r + 1, device=w.device)
            ys, ye, xs_, xe = max(0, y - r), min(H, y + r + 1), max(0, x - r), min(W, x + r + 1)
            win[ys - (y - r):ye - (y - r), xs_ - (x - r):xe - (x - r)] = w[ys:ye, xs_:xe]
            res.append(win.cpu().numpy())
        out.append(np.stack(res))
    return np.stack(out)                    # (P, 2, 2r+1, 2r+1)


def main(scene):
    S = E.SSS("CAR1") if scene == "sss" else E.LR3S()
    sfx = "" if scene == "sss" else "_LR3"
    ub = "U" if scene == "sss" else "U_LR3"
    nets = {"U": ("U", RU.load_am(C.MODELS115 / f"{ub}_r0.pt"))}
    for a in ("G", "T", "D"):
        p = C.MODELS / f"{a}{sfx}_r0.pt"
        if p.exists():
            nets[a] = (R6.descs_of(f"{a}{sfx}_r0"), R6.load_t(p))
    if scene == "sss" and (C.MODELS114 / "M_r0.pt").exists():
        import recon_r114 as RP
        nets["M"] = ("M", RP.load_am(C.MODELS114 / "M_r0.pt"))
    out_dir = C.OUT / "vis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag in VIEWS[scene]:
        if tag not in S.V:
            continue
        v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls = S.prepare(tag)
        xf = E.xfields(dsc)
        gp = RO.guide_planes(dsc["key"], E.rgbs(dsc, "rho"), dsc["ok"], g4["normal"], g4["depth"], C.LUMA)
        Td = torch.as_tensor(ref_mean, dtype=torch.float32, device="cuda")
        tb = RO.tb_masks(Td[3:6] + Td[6:9], Td[6:9], Td[0:3] + Td[3:6], gp, C.LUMA)
        mom = {a: [] for a in nets}
        first = None
        for r in range(REPS):
            comps = S.frame(cam, SPP, E.eval_seed(scene, v["index"], SPP, 40 + r, "CAR1"))
            low, high = comps[0:3] + comps[3:6], comps[6:9]
            if r == 0:
                first = comps.cpu().numpy()
            for a, (kind, net) in nets.items():
                if kind == "U":
                    lo, hi = RU.run_u(net, low, high, SPP, g4, fused=True)
                elif kind == "M":
                    import recon_r114 as RP
                    lo, hi = RP.run_am(net, "M", low, high, SPP, g4, fused=True)
                else:
                    lo, hi = R6.run_t(net, low, high, SPP, g4, R6.stack_fields([xf[x] for x in kind]), fused=True)
                mom[a].append((lo + hi).cpu().numpy())
        rec = {"ref_total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9], "ref_e2h": ref_mean[3:6] + ref_mean[6:9], "input4": first,
               "tb": tb["transport_boundary"].cpu().numpy(), "mu_R1": xf["R1"]["mu"].cpu().numpy(), "mu_edir": xf["edir"]["mu"].cpu().numpy(),
               "alb": g4["alb"].cpu().numpy()}
        for a, ys in mom.items():
            ys = np.stack(ys)
            rec[f"{a}|mean"] = ys.mean(0).astype(np.float32)
            rec[f"{a}|std"] = ys.std(0, ddof=1).astype(np.float32)
        # kernels / beta / relations of replicate 0
        comps = S.frame(cam, SPP, E.eval_seed(scene, v["index"], SPP, 40, "CAR1"))
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        tbm = tb["transport_boundary"]
        idx = torch.nonzero(tbm)
        pix = []
        if len(idx):
            g = torch.Generator(device="cpu").manual_seed(116)
            sel = torch.randperm(len(idx), generator=g)[:4]
            pix = [tuple(int(z) for z in idx[i]) for i in sel]
        rec["kernel_pixels"] = np.asarray(pix, np.int64)
        for a in ("U", "T"):
            if a not in nets:
                continue
            kind, net = nets[a]
            xs = None if kind == "U" else R6.stack_fields([xf[x] for x in kind])
            lg, beta = logits_of(net, "U" if kind == "U" else "T", low, high, g4, xs)
            if pix:
                rec[f"{a}|kernels"] = kernels(lg, low, high, pix)
            if beta is not None:
                rec[f"{a}|beta"] = beta[0].cpu().numpy().astype(np.float32)
        for name in ("R1", "edir"):
            f = xf[name]
            la = R6.relation(f["mu"][None, None], f["sig"][None, None], f["valid"][None, None], 2)
            rec[f"logA_{name}_d2_right"] = la[0, 2 * 5 + 3].cpu().numpy().astype(np.float32)
        np.savez_compressed(out_dir / f"{scene}_{tag}.npz", **rec)
        S.flush()
        print("VIS", scene, tag, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    main(ap.parse_args().scene)
