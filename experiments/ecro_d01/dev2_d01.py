"""WL119A development check (NOT evidence; seed family 96xxxx): EXC operator closure and the source-encoding diagnostic on the
fixture S; readout split by event-2 class.  python dev2_d01.py OUT"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import tracer_d01 as T  # noqa: E402


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); R = {}
    t = time.perf_counter(); Te, info = T.build_exc('diel', samples=512, seed=960001); R['exc_s'] = time.perf_counter() - t; R['exc'] = info
    ctx = T.Ctx(C.FIXTURES['S'], 'V0', 128)
    s = ctx.source(C.FIXTURES['S']['lights'])
    t = time.perf_counter(); tab = ctx.build_table(1024, 960002, sub=1, glass_samples=512); R['table_s'] = time.perf_counter() - t
    L = ctx.L; ns = 32
    bq = ctx.apply_exc_first(Te, s)
    f1 = tab['F1'][L.NRECT:L.NRECT + ns]
    R['F1_sum'] = float(f1.sum()); R['exc_bq_sum'] = float(bq.sum())
    R['src_enc_rel_l1'] = float(np.abs(bq - f1).sum() / f1.sum())
    R['F1_patch_sums'] = f1.sum((1, 2)).round(3).tolist(); R['exc_patch_sums'] = bq.sum((1, 2)).round(3).tolist()
    dec, rd, miss = ctx.camera(32, 960003, tables=[{'T': tab['T'].ravel(), 'sub': 1}])
    R['readout_x2_nondiel'] = float(rd[..., 0, 0, :].mean()); R['readout_x2_diel'] = float(rd[..., 0, 1, :].mean())
    R['true_high_addr_c1'] = float(dec[..., T.B_ADDR + 3, :].mean()); R['true_high_addr_c2'] = float(dec[..., T.B_ADDR + 4, :].mean())
    R['miss'] = miss.tolist()
    print(json.dumps(R, indent=1), flush=True)
    C.jd(R, out / 'dev2.json'); np.save(out / 'exc_dev.npy', Te)


if __name__ == '__main__':
    main(sys.argv[1])
    os._exit(0)
