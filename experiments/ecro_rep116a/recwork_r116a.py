"""WL116A renderer-free reconstruction workload for the Nsight Systems GPU-metrics run (DRAM read / write bandwidth, SM issue,
warps in flight, sampled at 20 kHz, attributed to kernels by nsys_r116a.py). Loads the inputs saved by prof_r116a.py stages
(stageA/inputs/<name>.pt) and the U_r0 / T_r0 checkpoints, warms every path, then runs N eager reconstructions per arm, each
inside NVTX ranges 'A:<name>/<arm>/<phase>' (prof_r116a.recon_inst phases; U: run_u statements, T: run_t statements (historical
operator), Tx: run_x statements (exact-execution operator)).
(Nsight Compute 2026.2 could not launch a profiled process on this host: silent exit under ssh, fail-fast 0xC0000409 when
detached; hardware counters therefore come from nsys GPU-metrics sampling.)

nsys profile --gpu-metrics-devices=all ... python recwork_r116a.py <name> [--arms U T Tx] [--n 20]
"""
import argparse

import torch

import common_r116a as C
import recon_r115 as RU
import recon_r116 as R6


def main(name, arms, n):
    import prof_r116a as PA
    d = torch.load(C.OUT / "stageA" / "inputs" / f"{name}.pt")
    dev = lambda g: {k: (dev(v) if isinstance(v, dict) else v.cuda()) for k, v in g.items()}
    low, high = d["low"].cuda(), d["high"].cuda()
    gU, gT = dev(d["gU"]), dev(d["gT"])
    sfx = "_LR3" if name.startswith("lr3") else ""
    unet = RU.load_am(C.MODELS115 / f"U{sfx}_r0.pt")
    tnet = R6.load_t(C.MODELS116 / f"T{sfx}_r0.pt")
    fns = {"U": lambda: RU.run_u(unet, low, high, 4, gU, fused=True),
           "T": lambda: R6.run_t(tnet, low, high, 4, gT, gT["x"], fused=True),
           "Tx": lambda: __import__("recon_r116a").run_x(tnet, low, high, 4, gT, gT["x"])}
    for a in arms:
        for _ in range(3):
            fns[a]()
    torch.cuda.synchronize()
    kind = {"U": "U", "T": "T", "Tx": "X"}
    for a in arms:
        net, g = (unet, gU) if a == "U" else (tnet, gT)
        for _ in range(n):
            PA.recon_inst(kind[a], net, low, high, 4, g, g.get("x"), PA.Phases(f"{name}/{a}"))
            torch.cuda.synchronize()
    print("RECWORK_DONE", name, arms, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--arms", nargs="+", default=["U", "T"])
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    main(a.name, a.arms, a.n)
