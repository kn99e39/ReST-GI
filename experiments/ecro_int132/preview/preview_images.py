"""WL132 PREVIEW images (owner request, 2026-12-16). Not a protocol evaluation: no gate, no verdict, no input of phase 2.

Reads the frames written by `eval132_lr3.py --worker intframes` (unchanged protocol renderer, 2 x 512 spp) and the stored historical
reference static_V0.npz (65,536 spp, GI = full - DI; the protocol reference C0 is rendered only in phase 2). CPU only.

  python preview_images.py --frames DIR --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'ecro_lr3_114a'))
from analyze114a import ldr, metrics  # noqa: E402

REF = Path('C:/Users/dna10/TransGI-Reproduction-data/runs/living_room_3/reference/static_V0.npz')
NAMES = {'C2': 'Native ECRO (WL114C weights)', 'C3s_s13201': 'Scalar, seed 13201', 'C3s_s13202': 'Scalar, seed 13202',
         'C3_s13201': 'H2, seed 13201'}
ERR_MAX = 0.25       # one absolute error scale (display units) for every error panel
DIFF_MAX = 0.05      # H2 - scalar, display units


def load(frames, tag):
    hs = [np.load(frames / f'{tag}_h{h}.npz') for h in (0, 1)]
    m = {k: np.mean([h[k] for h in hs], 0, dtype=np.float64) for k in ('EMIT', 'E1', 'E2', 'HIGH_single', 'HIGH_tail')}
    gi = m['E2'] + m['HIGH_single'] + m['HIGH_tail']
    return {'gi': gi, 'full': m['EMIT'] + m['E1'] + gi}


def sheet(path, ref, arms, key, title):
    n = len(arms) + 1
    fig, ax = plt.subplots(2, n, figsize=(5.2 * n, 6.9), constrained_layout=True)
    ax[0, 0].imshow(ldr(ref[key])); ax[0, 0].set_title('Path-traced reference (65,536 spp)')
    ax[1, 0].axis('off')
    im = None
    for i, (t, a) in enumerate(arms.items(), 1):
        ax[0, i].imshow(ldr(a[key])); ax[0, i].set_title(NAMES.get(t, t))
        im = ax[1, i].imshow(np.abs(ldr(a[key]) - ldr(ref[key])).mean(-1), vmin=0, vmax=ERR_MAX, cmap='magma')
        ax[1, i].set_title(f'|error|, LDR RMSE {metrics(a[key], ref[key])["ldr_rmse"]:.4f}')
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    fig.colorbar(im, ax=ax[1, :], shrink=.8, label='absolute error (display units)')
    fig.suptitle(title + '   [PREVIEW, not the phase-2 evaluation]')
    fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    fr, out = Path(a.frames), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = np.load(REF)
    ref = {k: r[k].astype(np.float64) for k in ('gi', 'full')}
    arms = {t: load(fr, t) for t in NAMES if (fr / f'{t}_h1.npz').exists()}
    assert arms, f'no frames in {fr}'
    sheet(out / 'comparison_full_image.png', ref, arms, 'full', 'Living room: full image')
    sheet(out / 'comparison_indirect_light.png', ref, arms, 'gi', 'Living room: indirect light only')
    for t, x in [('reference', ref)] + list(arms.items()):
        for k, nm in (('full', 'full_image'), ('gi', 'indirect_light')):
            stem = NAMES.get(t, t).split(' (')[0].lower().replace(', ', '_').replace(' ', '_')
            plt.imsave(out / f'{stem}_{nm}.png', ldr(x[k]))
    res = {'note': 'PREVIEW; reference = historical static_V0.npz, not protocol C0', 'arms': {
        t: {k: {m: v for m, v in metrics(x[k], ref[k]).items() if isinstance(v, float)} for k in ('gi', 'full')} for t, x in arms.items()}}
    if 'C3_s13201' in arms and 'C3s_s13201' in arms:
        d = (ldr(arms['C3_s13201']['gi']) - ldr(arms['C3s_s13201']['gi'])).mean(-1)
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        im = ax.imshow(d, vmin=-DIFF_MAX, vmax=DIFF_MAX, cmap='RdBu_r'); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, label='display units'); ax.set_title('H2 minus scalar (seed 13201), indirect light   [PREVIEW]')
        fig.savefig(out / 'h2_minus_scalar_indirect_light.png', dpi=120); plt.close(fig)
        res['h2_minus_scalar_gi_ldr_rms'] = float(np.sqrt((d ** 2).mean()))
    (out / 'preview_metrics.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('PREVIEW', json.dumps({t: {k: round(v[k]['ldr_rmse'], 4) for k in v} for t, v in res['arms'].items()}))


if __name__ == '__main__':
    main()
