"""D01 development smoke (NOT evidence; seed family 9xxxxx; outputs results/ecro_d01/dev). Checks that every tracer function runs,
that the Q decomposition total agrees with Mitsuba 'path' within noise, and measures timings for the ETA.
  python dev_d01.py OUT [fixture]"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import tracer_d01 as T  # noqa: E402


def main(out, fix='S'):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cfg = C.FIXTURES[fix]; R = {}
    t = time.perf_counter(); ref = T.reference(cfg, 'V0', 128, 256, 900001, 'path'); R['ref_path_128_256spp_s'] = time.perf_counter() - t
    np.save(out / f'dev_ref_{fix}.npy', ref)
    ctx = T.Ctx(cfg, 'V0', 128)
    t = time.perf_counter(); dec = ctx.camera(64, 900002); R['camera_128_64spp_s'] = time.perf_counter() - t
    np.save(out / f'dev_dec_{fix}.npy', dec.astype(np.float32))
    tot = dec[..., T.B_TOTAL, :]
    R['ref_mean'] = float(ref.mean()); R['dec_total_mean'] = float(tot.mean())
    R['rule_sums'] = [float(dec[..., 2 + r * 6: 8 + r * 6, :].sum(2).mean() + dec[..., T.B_EMITVIS, :].mean()) for r in range(3)]
    t = time.perf_counter(); b = ctx.render_b(64, 900003); R['render_b_s'] = time.perf_counter() - t
    R['b_total_mean'] = float(b[..., 3, :].mean()); R['bcov_tag_mean'] = float(dec[..., T.B_BCOV:T.B_BCOV + 3, :].sum(2).mean())
    t = time.perf_counter(); s = ctx.source(cfg['lights']); R['source_s'] = time.perf_counter() - t; R['source_sum'] = float(s.sum())
    t = time.perf_counter(); hit, dbin, _ = ctx.state_rays(); R['state_rays_s'] = time.perf_counter() - t
    R['state_hit_frac'] = float((hit >= 0).mean()); R['N'] = ctx.L.N
    t = time.perf_counter(); tab = ctx.build_table(256, 900004, sub=1, glass_samples=64); R['table_s'] = time.perf_counter() - t
    R['table_mean_lambert'] = float(tab['T'][~ctx.L.diel_patch].mean()); R['table_mean_diel'] = float(tab['T'][ctx.L.diel_patch].mean()) if ctx.L.diel_patch.any() else None
    t = time.perf_counter(); dec2, rd, miss = ctx.camera(32, 900005, tables=[{'T': tab['T'].ravel(), 'sub': 1}]); R['readout_s'] = time.perf_counter() - t
    hi = dec2[..., 2 + 6 + 2, :] + dec2[..., 2 + 6 + 5, :]
    R['readout_mean'] = float(rd[..., 0, :].mean()); R['true_high_R1_mean'] = float(hi.mean()); R['miss'] = miss.tolist()
    m, P = ctx.masks(); R['mask_counts'] = {int(k): int((m == k).sum()) for k in np.unique(m)}
    print(json.dumps(R, indent=1), flush=True)
    C.jd(R, out / f'dev_{fix}.json')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'S')
    os._exit(0)
