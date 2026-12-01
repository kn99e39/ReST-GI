"""WL117 reviewer-figure data (GPU, a few minutes; run after the primary chain, before the GPU is returned) + a contention-check
artefact test.

  python figdata117.py OUT_DIR
1. LR3 VDEN F_10202, V0 640 x 360: B1 (eager reference path, host hand-off) vs B3 (compiled heads + CUDA graph + frozen frame) at
   4 spp, the same seed (4000) -> matched renders and absolute error maps; B3 converged readout (512 spp, seed 5001, b = 4) saved
   next to the WL114C stored readout of the same checkpoint (rendered on LabServer69: a cross-GPU comparison, labelled).
2. Contention-check artefact: does bench117.contention() report our OWN just-finished GPU work? 200 B3 static frames, then
   contention() immediately, then again after a 3 s pause; plus a 0.25 s nvidia-smi utilisation trace after the same burst.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_lr3 as R  # noqa: E402
import env117 as E  # noqa: E402
import bench117 as BN  # noqa: E402
import torch  # noqa: E402

CK = str(R.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt')
REF = R.REPO / 'results' / 'ecro_lr3_114c' / 'eval' / 'VDEN_F_10202_spp512_h0.npz'


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    meta = {'versions': E.versions(), 'ckpt': CK}
    rt1 = R.LR3(CK, 'B1')
    rt1.init_state(use_npz_relation=True)
    acc = rt1.frame(rt1.Bd, 4, 4000)
    p1 = R.P.pack(acc, rt1.W, rt1.H, 4)
    B1 = rt1.B.detach().double().cpu()
    del rt1; torch.cuda.empty_cache()
    rt3 = R.LR3(CK, 'B3', graph=True, gen_opts={'compile': True})
    rt3.init_state(use_npz_relation=True)
    img3, comp3 = rt3.frame(rt3.Bd, 4, 4000)
    a3 = (comp3.double() / 4).cpu().numpy()
    p3 = {nm: np.stack([a3[3 * i + ch].reshape(rt3.H, rt3.W) for ch in range(3)], -1).astype(np.float32) for i, nm in enumerate(('e1', 'e2', 'hl'))}
    B3 = rt3.B.detach().double().cpu()
    meta['table_B3_vs_B1'] = {'rel_l1': float((B3 - B1).abs().sum() / B1.abs().sum()), 'max_abs': float((B3 - B1).abs().max())}
    meta['frame_B3_vs_B1_4spp'] = {k: {'max_abs': float(np.abs(p3[k] - p1[k]).max()), 'mean_rel': abs(float(p3[k].mean() / p1[k].mean()) - 1.0)} for k in p3}
    t = time.perf_counter(); r3 = rt3.readout(rt3.Bd, 512, 5001, 4); meta['readout_512_s'] = time.perf_counter() - t
    np.savez_compressed(out / 'lr3_frames_F10202.npz', **{f'B1_4spp_{k}': p1[k] for k in p1}, **{f'B3_4spp_{k}': p3[k] for k in p3},
                        **{f'B3_512_h0_{k}': r3[k] for k in r3})
    if REF.exists():
        z = np.load(REF)
        meta['readout_B3_local_vs_WL114C_server'] = {k: abs(float(r3[k].astype(np.float64).mean() / z[k].astype(np.float64).mean()) - 1.0) for k in ('e1', 'e2', 'hl')}
    # ---- contention artefact test (no foreign process expected; WL116B / VisModeling paused)
    E.sync()
    for i in range(200):
        rt3.op_static(1, 9800 + i)
    E.sync()
    meta['contention_immediately_after_burst'] = BN.contention()
    time.sleep(3.0)
    meta['contention_3s_after'] = BN.contention()
    for i in range(200):
        rt3.op_static(1, 9900 + i)
    E.sync(); t0 = time.perf_counter(); trace = []
    while time.perf_counter() - t0 < 6.0:
        trace.append((round(time.perf_counter() - t0, 2), BN.nvsmi()[0])); time.sleep(0.25)
    meta['util_trace_after_burst'] = trace
    BN.jdump(meta, out / 'figdata117.json')
    print(json.dumps({k: v for k, v in meta.items() if k != 'versions'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
