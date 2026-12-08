"""WL118D reviewer package -> evaluation/118D: figures, review JSONs, protocol copies, manifest (sha256), index.html and its PDF.
Run from the repository root with a python that has numpy + matplotlib (TransGI_Reproduction venv):
    python experiments/ecro_learn118d/package118d.py
Reads results/ecro_learn118d/stageA (gitignored local copy of the LabServer69 Stage A results without checkpoints and replicas), the
Amendment 2 renders results/ecro_learn118d/stageA/amd2, the WL118C Amendment 1 reference / oracle frames
results/ecro_stab118c/amd1/bmw_frames, and the WL114C LR3 readouts / Ref-65. Every render is descriptive (Amendment 2)."""
import hashlib, html, json, os, shutil, subprocess, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

E = Path(os.environ.get('WL118D_PKG_OUT', 'evaluation/118D'))
R = Path('results/ecro_learn118d/stageA')
FR = R / 'amd2' / 'bmw_frames'
FR1 = Path('results/ecro_stab118c/amd1/bmw_frames')
LR = R / 'amd2' / 'lr3_render'
W114 = Path('results/ecro_lr3_114c/eval')
REF65 = Path(r'C:\Users\dna10\TransGI-Reproduction-data\runs\living_room_3\reference\static_V0.npz')
P = Path('experiments/ecro_learn118d/protocol')
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
HIGHB = ('h', 'c7_12', 'c13_24', 'c25_48', 'c49_96')
COMPS = ('whole', 'single', 'global')
SEEDS = (10202, 10203)
ARMS = ('own_ord', 'prd_ord', 'own_hp', 'prd_hp')
STY = {'own_ord': ('tab:red', ':'), 'prd_ord': ('tab:blue', ':'), 'own_hp': ('tab:red', '-'), 'prd_hp': ('tab:blue', '-')}
ARMLAB = {'own_ord': 'OWN loss, ordinary 64-spp targets', 'prd_ord': 'PRD loss, ordinary 64-spp targets',
          'own_hp': 'OWN loss, 1,024-spp targets', 'prd_hp': 'PRD loss, 1,024-spp targets'}
BTAGS = ['prd_hp_s10202', 'prd_hp_s10203', 'prd_ord_s10202', 'own_hp_s10202']
BLAB = {'oracle': 'oracle table\n(own representation)', 'prd_hp_s10202': 'PRD, 1,024-spp targets\nseed 10202, step 3,000',
        'prd_hp_s10203': 'PRD, 1,024-spp targets\nseed 10203, step 3,000', 'prd_ord_s10202': 'PRD, 64-spp targets\nseed 10202, step 3,000',
        'own_hp_s10202': 'OWN, 1,024-spp targets\nseed 10202 (dead, step 1,075)'}
LTAGS = ['prd_hp_s10202', 'prd_ord_s10202', 'own_hp_s10202']
PCT = 99.9


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def srgb(img, expo=1.0):
    img = np.clip(img * expo, 0, None)
    return np.clip(np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(img, 1 / 2.4) - 0.055), 0, 1)


def lum(img):
    return img @ np.array([0.2126, 0.7152, 0.0722])


def mean_halves(p0, p1):
    a, b = np.load(p0), np.load(p1)
    return {k: 0.5 * (a[k].astype(np.float64) + b[k].astype(np.float64)) for k in a.files if a[k].ndim == 3}


def err_panel(a, x, ref, M):
    return a.imshow(np.abs(lum(x) - lum(ref)), cmap='magma', norm=matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=M))


def rl1(x, r):
    return float(np.abs(x - r).sum() / r.sum()), float((x.sum() - r.sum()) / r.sum())


# ---------------------------------------------------------------- A1
def fig_a1_noise(path, A):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for sc, ls in (('bmw', '-'), ('lr3', '--')):
        Pl = A[sc]['pooled_weighted_by_light_sum_P']
        for c, col in zip(COMPS, ('k', 'tab:orange', 'tab:green')):
            s = sorted((int(k) for k in Pl[c] if Pl[c][k]['n_lights'] == 16))
            for a, key in zip(axs, ('conv_rel_l1', 'energy_frac_rse_gt_1', 'var_ratio')):
                a.plot(s, [Pl[c][str(x)][key] for x in s], ls, color=col, marker='o', ms=3, label=f'{"BMW27" if sc == "bmw" else "LR3"} {c}')
    for a, t in zip(axs, ('rel L1 between two independent estimates at budget s', 'share of energy in slots with relative standard error > 1',
                          'variance scaling ratio (1 = variance falls as 1 / s)')):
        a.set_xscale('log', base=2); a.set_xlabel('target budget s (spp per (patch, bin) slot)'); a.set_title(t, fontsize=10); a.grid(alpha=.3)
    axs[1].axhline(0.5, color='grey', lw=.8); axs[1].text(64, 0.51, 'N1 threshold 0.5', fontsize=8, color='grey')
    axs[2].axhspan(0.5, 2, color='grey', alpha=.08); axs[0].legend(fontsize=8)
    fig.suptitle('A1 target reliability (16 dev-validation lights per scene; 64 independent replicas of 64 spp; pooled, weighted by light energy)', fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def fig_a1_scale(path, A):
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for sc, ls in (('bmw', '-'), ('lr3', '--')):
        L = A[sc]['loss_scale']
        s = sorted(int(k) for k in L)
        for nm, col in (('own', 'tab:red'), ('prd', 'tab:blue')):
            g = [L[str(x)][nm]['gamma_common'] for x in s]
            axs[0].plot(s, [v['median'] for v in g], ls, color=col, marker='o', ms=3, label=f'{"BMW27" if sc == "bmw" else "LR3"} {nm.upper()}')
            axs[0].fill_between(s, [v['q25'] for v in g], [v['q75'] for v in g], color=col, alpha=.12)
            axs[1].plot(s, [L[str(x)][nm]['loss_at_1_over_loss_at_0']['median'] for x in s], ls, color=col, marker='o', ms=3,
                        label=f'{"BMW27" if sc == "bmw" else "LR3"} {nm.upper()}')
    for a in axs:
        a.set_xscale('log', base=2); a.set_yscale('log'); a.set_xlabel('target budget s (spp)'); a.grid(alpha=.3, which='both'); a.legend(fontsize=8)
    axs[0].set_title('loss-optimal common output scale gamma* of the expectation stand-in P\nagainst a target realization at budget s (median, quartiles)', fontsize=10)
    axs[1].axhline(1, color='grey', lw=.8)
    axs[1].set_title('loss at scale 1 over loss at zero output (above 1: the loss prefers zero output)', fontsize=10)
    fig.suptitle('A1 loss contract: OWN (denominator from the noisy target) vs PRD (denominator from the prediction)', fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


# ---------------------------------------------------------------- A2
def fig_a2_ladder(path, a2):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    L = a2['C1_ladder']
    lab = [f'{x["table"]}\ncam {x["camera_spp"]}\nref {x["reference_spp"]}' for x in L]
    axs[0].bar(range(len(L)), [x['rel_l1'] for x in L], color='tab:gray'); axs[0].set_xticks(range(len(L))); axs[0].set_xticklabels(lab, fontsize=7.5)
    axs[0].axhline(0.5 * a2['C0_wl118c_condition']['HIGH']['rel_l1'], color='tab:red', lw=.8)
    axs[0].text(0, 0.5 * a2['C0_wl118c_condition']['HIGH']['rel_l1'] + 0.01, 'R1: 0.5 x WL118C condition', fontsize=8, color='tab:red')
    axs[0].set_title('C1: raw HIGH (events 3-96) rel L1, oracle readout vs reference,\nby precision (table / camera spp / reference spp)', fontsize=10)
    for key, col, lb in (('C2', 'tab:purple', 'HIGH (events 3-96)'), ('C5_GI', 'tab:green', 'GI (event 2 + HIGH)'), ('C4_LOW', 'tab:orange', 'LOW (events 1-2)')):
        b = [a2[key][f'block{k}'] for k in (1, 4, 16)]
        axs[1].plot([1, 4, 16], [x['nc_sys_rel_rmse'] for x in b], '-o', color=col, label=lb + ' systematic')
        axs[1].plot([1, 4, 16], [x['noise_rel_rmse_removed'] for x in b], ':', color=col, label=lb + ' noise removed')
    axs[1].axhline(0.25, color='grey', lw=.8); axs[1].set_xscale('log', base=2); axs[1].set_xlabel('pixel block size')
    axs[1].set_title('C2 / C4 / C5: noise-corrected systematic relative RMS error\n(independent table and camera halves; reference 2 x 32,768 spp)', fontsize=10)
    axs[1].legend(fontsize=7.5); axs[1].grid(alpha=.3)
    cg = a2['CG_group_bias']
    for i, comp in enumerate(('HIGH', 'GI', 'LOW')):
        g = cg[comp]['pooled']
        axs[2].errorbar(i, g['bias'], yerr=3 * g['se'], fmt='o', color='k', capsize=5)
        axs[2].scatter([i] * len(g['d_g']), g['d_g'], s=10, color='tab:gray', alpha=.6)
    axs[2].axhline(0, color='grey', lw=.8); axs[2].set_xticks(range(3)); axs[2].set_xticklabels(['HIGH', 'GI', 'LOW'])
    axs[2].set_title('CG: relative bias of the oracle frame vs reference\n(mean of 8 independent pairs, bars = 3 SE, 7 dof; dots = pairs)', fontsize=10)
    fig.suptitle('A2 oracle / readout fidelity on BMW27 (scene emitter, six cameras)', fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def fig_a2_maps(path, mp, M, expo):
    cols = [('ref_high', 'reference events 3-96\n(65,536 spp)'), ('oracle_high', 'oracle-table readout\n(16,384 table spp, 8,192 camera spp)'),
            ('absdiff', '|oracle - reference|'), ('noise_sd', 'noise standard deviation\nof that difference')]
    fig, axs = plt.subplots(6, 4, figsize=(15, 13.5), gridspec_kw={'hspace': 0.06, 'wspace': 0.03})
    for c in range(6):
        for j, (k, t) in enumerate(cols):
            a = axs[c, j]; x = mp[f'{k}_{c}'].astype(np.float64)
            if k in ('absdiff', 'noise_sd'):
                im = a.imshow(lum(x), cmap='magma', norm=matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=M))
            else:
                a.imshow(srgb(x, expo))
            a.set_xticks([]); a.set_yticks([])
            if c == 0:
                a.set_title(t, fontsize=9)
            if j == 0:
                a.set_ylabel(f'camera {c + 1}', fontsize=9)
    fig.subplots_adjust(left=.03, right=.92, top=.92, bottom=.01)
    cax = fig.add_axes([.93, .1, .01, .75]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(f'luminance (radiance units), square-root display 0..M, M = {M:.3g}', fontsize=9)
    fig.suptitle(f'A2 maps: the representation\'s own oracle table vs the reference, learned part only (sRGB exposure x{expo:g}; errors on the BMW27 package scale M)', fontsize=11)
    fig.savefig(path, dpi=90); plt.close(fig)


# ---------------------------------------------------------------- A3
def load_eval(sc, s):
    return json.loads((R / 'eval' / f'eval_{sc}_{s}.json').read_text())


def fig_a3_curves(path, key, title, ylab):
    fig, axs = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for r, sc in enumerate(('bmw', 'lr3')):
        Ev = load_eval(sc, 'EVAL')
        for c, comp in enumerate(COMPS):
            a = axs[r, c]
            for arm in ARMS:
                col, ls = STY[arm]
                for s in SEEDS:
                    st = [x for x in (500, 1000, 1500, 2000, 2500, 3000) if f'{arm}_s{s}@{x}' in Ev]
                    a.plot(st, [Ev[f'{arm}_s{s}@{x}'][comp][key] for x in st], ls, color=col, marker='o' if s == 10202 else 's', ms=3,
                           label=f'{ARMLAB[arm]}, seed {s}' if (r, c) == (0, 0) else None)
            if key == 'rel_l1':
                thr = Ev[f'prd_hp_s10202@3000'][comp]['progress_thr']
                a.axhline(thr, color='tab:green', lw=1); a.text(520, thr * 1.03, f'progress threshold {thr:.2f}', fontsize=8, color='tab:green')
            a.axhline(1, color='grey', lw=.8, ls='--')
            a.set_title(f'{"BMW27" if sc == "bmw" else "LR3"}, {comp}', fontsize=10); a.grid(alpha=.3)
            if c == 0:
                a.set_ylabel(ylab)
            if r == 1:
                a.set_xlabel('training step')
    fig.legend(loc='lower center', ncol=4, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, .06, 1, .96)); fig.savefig(path, dpi=100); plt.close(fig)


def fig_a3_pt(path):
    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    for a, sc in zip(axs, ('bmw', 'lr3')):
        Ev = load_eval(sc, 'EVAL'); w = 0.1; x = 0
        for arm in ARMS:
            for s in SEEDS:
                v = Ev[f'{arm}_s{s}@3000']
                a.bar(np.arange(3) + x * w - 0.35, [v[c]['pred_over_target'] for c in COMPS], w, color=STY[arm][0],
                      alpha=1.0 if 'hp' in arm else 0.45, label=f'{arm}, seed {s}')
                x += 1
        a.axhline(1, color='k', lw=.8); a.axhspan(0.5, 2, color='grey', alpha=.08); a.set_xticks(range(3)); a.set_xticklabels(COMPS)
        a.set_title(f'{"BMW27" if sc == "bmw" else "LR3"}: prediction / target sum at step 3,000 (EVAL)', fontsize=10); a.legend(fontsize=7, ncol=2)
    fig.suptitle('A3: energy scale of the learned tables on the independent EVAL targets (OWN runs on BMW27 are dead: 0)', fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def fig_train_pt(path):
    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    for a, sc in zip(axs, ('bmw', 'lr3')):
        for arm in ARMS:
            for s in SEEDS:
                rows = [json.loads(l) for l in open(R / 'runs' / f'{sc}_{arm}_s{s}' / 'steps.jsonl')]
                v = [(r['step'], max(r['pred_over_target'], 1e-4)) for r in rows if 'pred_over_target' in r]
                a.plot([x for x, _ in v], [y for _, y in v], STY[arm][1], color=STY[arm][0], lw=.9, label=f'{arm}, seed {s}')
        a.set_yscale('log'); a.axhline(0.05, color='grey', lw=.8); a.grid(alpha=.3); a.set_xlabel('training step'); a.legend(fontsize=7, ncol=2)
        a.set_title(f'{"BMW27" if sc == "bmw" else "LR3"}: training prediction / target sum (training items; 1e-4 = dead output)', fontsize=10)
    fig.suptitle('A3 training dynamics (failed evidence included): OWN collapses on BMW27 with ordinary AND 1,024-spp targets; PRD stays on scale', fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


# ---------------------------------------------------------------- renders
def bmw_frames():
    meta = json.loads((FR / 'frames_meta.json').read_text())
    out = []
    for ci, name in enumerate(meta['cameras']):
        r = mean_halves(FR1 / f'reference_cam{ci:02d}_h0.npz', FR1 / f'reference_cam{ci:02d}_h1.npz')
        high = sum(r[f'ref_{b}'] for b in HIGHB if f'ref_{b}' in r)
        f = {'name': name, 'ref': r['ref_e1'] + r['ref_e2'] + high, 'ref_high': high, 'ref_gi': r['ref_e2'] + high}
        for t in ['oracle'] + BTAGS:
            d = FR1 if t == 'oracle' else FR
            z = mean_halves(d / f'{t}_cam{ci:02d}_h0.npz', d / f'{t}_cam{ci:02d}_h1.npz')
            f[t] = z['ecro_e1'] + z['ecro_e2'] + z['ecro_hl']; f[t + '_hl'] = z['ecro_hl']; f[t + '_gi'] = z['ecro_e2'] + z['ecro_hl']
        out.append(f)
    return meta, out


def fig_bmw(path, fr, idx, M, expo, part):
    keys = ['oracle'] + BTAGS
    refk, sfx = ('ref', '') if part == 'whole' else ('ref_high', '_hl')
    cols = [(refk, 'reference' + ('' if part == 'whole' else '\nevents 3-96'))] + [(k, BLAB[k]) for k in keys] + [('e:' + k, '|' + BLAB[k].split('\n')[0] + ' - ref|') for k in keys]
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(2.3 * len(cols) + 1, 1.45 * len(idx) + 1.2), gridspec_kw={'hspace': 0.08, 'wspace': 0.03})
    for r, i in enumerate(idx):
        f = fr[i]
        for c, (k, t) in enumerate(cols):
            a = axs[r, c]
            if k.startswith('e:'):
                im = err_panel(a, f[k[2:] + sfx], f[refk], M)
            else:
                a.imshow(srgb(f[k] if k == refk else f[k + sfx], expo))
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(t, fontsize=7.5)
            if c == 0:
                a.set_ylabel(f'camera {i + 1}', fontsize=8)
    fig.subplots_adjust(left=.02, right=.95, top=.86, bottom=.02)
    cax = fig.add_axes([.955, .08, .007, .74]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(f'absolute error, luminance, sqrt display 0..M, M = {M:.3g}', fontsize=8)
    what = 'whole ECRO frame (events 1-2 explicit + learned table)' if part == 'whole' else 'learned part only (table read at the event-2 vertex) vs reference events 3-96'
    fig.suptitle(f'BMW27, cameras {idx[0] + 1}-{idx[-1] + 1}: {what}; sRGB exposure x{expo:g}; errors on one absolute scale', fontsize=10)
    fig.savefig(path, dpi=100); plt.close(fig)


def lr3_frames():
    rd = lambda d, t: mean_halves(d / f'{t}_spp512_h0.npz', d / f'{t}_spp512_h1.npz')
    out = {'oracle_F': (lambda z: z['e2'] + z['hl'])(rd(W114, 'oracle_F'))}
    for t in LTAGS:
        z = rd(LR, t); out[t] = z['e2'] + z['hl']
    out['Ref65'] = np.load(REF65)['gi'].astype(np.float64)
    return out


def fig_lr3(path, L, M, expo):
    keys = [('Ref65', 'reference Ref-65 GI'), ('oracle_F', 'WL114C oracle table F'), ('prd_hp_s10202', 'PRD, 1,024-spp targets\nseed 10202, step 3,000'),
            ('prd_ord_s10202', 'PRD, 64-spp targets\nseed 10202, step 3,000'), ('own_hp_s10202', 'OWN, 1,024-spp targets\nseed 10202, step 3,000')]
    fig, axs = plt.subplots(2, 5, figsize=(22, 6.3), gridspec_kw={'hspace': 0.12, 'wspace': 0.03})
    for c, (k, t) in enumerate(keys):
        axs[0, c].imshow(srgb(L[k], expo)); axs[0, c].set_title(t, fontsize=10)
        if k == 'Ref65':
            axs[1, c].axis('off'); axs[1, c].text(.5, .5, 'error maps:\n|GI - Ref-65 GI|\n(luminance)', ha='center', va='center', fontsize=11)
        else:
            im = err_panel(axs[1, c], L[k], L['Ref65'], M)
        for a in axs[:, c]:
            a.set_xticks([]); a.set_yticks([])
    fig.subplots_adjust(left=.01, right=.95, top=.88, bottom=.02)
    cax = fig.add_axes([.955, .05, .008, .4]); cb = fig.colorbar(im, cax=cax)
    cb.set_label(f'absolute error, luminance, sqrt 0..M, M = {M:.3g}', fontsize=8.5)
    fig.suptitle(f'LR3 evaluation view (control scene): GI = e2 + learned table (2 x 512 spp readouts, sRGB exposure x{expo:g}) vs Ref-65; one absolute error scale', fontsize=11)
    fig.savefig(path, dpi=100); plt.close(fig)


def main():
    E.mkdir(parents=True, exist_ok=True)
    A = {sc: json.loads((R / f'a1_{sc}.json').read_text()) for sc in ('bmw', 'lr3')}
    a2 = json.loads((R / 'a2.json').read_text()); a12 = json.loads((R / 'a12_rules.json').read_text()); a3 = json.loads((R / 'a3_rules.json').read_text())
    mp = np.load(R / 'a2_maps.npz')
    meta, fr = bmw_frames()
    errs = [np.abs(lum(f[k]) - lum(f['ref'])).ravel() for f in fr for k in ['oracle'] + BTAGS] + \
           [np.abs(lum(f[k + '_hl']) - lum(f['ref_high'])).ravel() for f in fr for k in ['oracle'] + BTAGS] + \
           [lum(mp[f'absdiff_{c}'].astype(np.float64)).ravel() for c in range(6)]
    allerr = np.concatenate(errs); M = float(np.percentile(allerr, PCT)); Mmax = float(allerr.max())
    L = lr3_frames()
    lerr = np.concatenate([np.abs(lum(L[k]) - lum(L['Ref65'])).ravel() for k in ['oracle_F'] + LTAGS])
    ML = float(np.percentile(lerr, PCT)); MLmax = float(lerr.max())
    # descriptive image metrics (pooled over cameras)
    im = {'bmw': {}, 'lr3': {}}
    for t in ['oracle'] + BTAGS:
        g = [rl1(np.concatenate([lum(f[t + '_gi']).ravel() for f in fr]), np.concatenate([lum(f['ref_gi']).ravel() for f in fr]))]
        h = rl1(np.concatenate([lum(f[t + '_hl']).ravel() for f in fr]), np.concatenate([lum(f['ref_high']).ravel() for f in fr]))
        o = rl1(np.concatenate([lum(f[t + '_hl']).ravel() for f in fr]), np.concatenate([lum(f['oracle_hl']).ravel() for f in fr]))
        im['bmw'][t] = {'GI_vs_reference_rel_l1_bias': g[0], 'HIGH_vs_reference_rel_l1_bias': h, 'HIGH_vs_oracle_rel_l1_bias': o}
    for t in ['oracle_F'] + LTAGS:
        im['lr3'][t] = {'GI_vs_Ref65_rel_l1_bias': rl1(lum(L[t]), lum(L['Ref65'])), 'GI_vs_oracle_F_rel_l1_bias': rl1(lum(L[t]), lum(L['oracle_F']))}
    (E / 'amendment2_image_metrics_descriptive.json').write_text(json.dumps(im, indent=1))
    pc = lambda x: f'{100 * x:+.1f} %'
    figs = [
        ('a1_bmw27_vs_lr3_target_noise_by_budget_convergence_energy_share_variance_scaling.png', lambda p: fig_a1_noise(p, A),
         'A1: target noise by budget, BMW27 vs LR3',
         f'BMW27 variance falls as 1 / s (var_ratio 1.05-1.25, N2 holds), so the noise is finite-variance Monte-Carlo noise, but large: two '
         f'independent 1,024-spp estimates differ by rel L1 {A["bmw"]["pooled_weighted_by_light_sum_P"]["whole"]["1024"]["conv_rel_l1"]:.2f} '
         f'(LR3 {A["lr3"]["pooled_weighted_by_light_sum_P"]["whole"]["1024"]["conv_rel_l1"]:.3f}). At the training budget 64 spp '
         f'{100 * a12["bmw"]["N1"]["value"]:.0f} % of BMW27 energy sits in slots with relative standard error > 1 (N1 rule 50 %: not met; '
         f'{100 * A["bmw"]["pooled_weighted_by_light_sum_P"]["whole"]["64"]["energy_frac_rse_gt_0.3"]:.0f} % above 0.3). The concentrated transport '
         f'persists in independent estimates (top-0.1 % slots carry {100 * a12["bmw"]["N3"]["ref_top01_share"]:.0f} % of energy; top-1 % precision at '
         f'1,024 spp {a12["bmw"]["N3"]["top1_precision_1024"]:.2f}; N3 holds).'),
        ('a1_own_vs_prd_loss_optimal_common_scale_and_loss_preference_for_zero_output_by_budget.png', lambda p: fig_a1_scale(p, A),
         'A1: OWN vs PRD loss-optimal scale by budget',
         f'BMW27: the OWN loss is minimised by scaling the expectation stand-in to gamma* {A["bmw"]["loss_scale"]["64"]["own"]["gamma_common"]["median"]:.3f} '
         f'at 64 spp and still {A["bmw"]["loss_scale"]["1024"]["own"]["gamma_common"]["median"]:.3f} at 1,024 spp, and it rates the zero output better than '
         f'the expectation (loss at 1 / loss at 0 = {A["bmw"]["loss_scale"]["64"]["own"]["loss_at_1_over_loss_at_0"]["median"]:.0f} at 64 spp, '
         f'{A["bmw"]["loss_scale"]["1024"]["own"]["loss_at_1_over_loss_at_0"]["median"]:.0f} at 1,024). PRD: gamma* 0.85-0.87, loss ratio < 1. '
         f'OWN / PRD ratio {a12["bmw"]["N4"]["ratio_64"]:.3f} -> {a12["bmw"]["N4"]["ratio_1024"]:.3f} (N4 holds: the OWN bias depends on precision but is '
         'far from removed at 16x the budget). LR3: both ~1. P is itself a 2,048-spp estimate, which dilutes gamma* below 1 for both losses.'),
        ('a2_bmw27_oracle_precision_ladder_noise_corrected_systematic_error_and_group_bias.png', lambda p: fig_a2_ladder(p, a2),
         'A2: oracle fidelity precision study',
         f'WL118C condition reproduced (HIGH rel L1 {a2["C0_wl118c_condition"]["HIGH"]["rel_l1"]:.3f}, bias {pc(a2["C0_wl118c_condition"]["HIGH"]["bias_rel"])}). '
         f'At full precision the raw HIGH rel L1 is still {a12["A2"]["full_precision"]["rel_l1"]:.3f} (R1, precision explains the WL118C discrepancy: '
         f'not met). The noise-corrected systematic HIGH error at 16 x 16 blocks is {a12["A2"]["R2"]["nc_sys_rel_rmse_block16"]:.3f} (established) with a '
         f'bias of {pc(a12["A2"]["R2"]["bias"])} +- {100 * a12["A2"]["R2"]["se"]:.1f} % (1 SE, 7 dof): R2 representation-limited. LOW (events 1-2, '
         f'explicit NEE) is equivalent to the reference (systematic {a12["A2"]["R3"]["nc_sys_rel_rmse_block16"]:.4f}, bias {pc(a12["A2"]["R3"]["bias"])}; R3 holds). '
         'Group pair g = 6 (HIGH -0.003, GI -0.003) is a heavy-tail outlier of the oracle estimator: one slot of oracle replica 55 holds 1,862 '
         '(other replica maxima 60-790), seen by cameras 2 and 3 (the top 100 pixels hold 29 % of the camera-2 HIGH); the reference halves are stable '
         '(post hoc check, descriptive; the frozen SE includes it).'),
        ('a2_bmw27_oracle_table_vs_reference_events_3_to_96_maps_six_cameras.png', lambda p: fig_a2_maps(p, mp, M, 8.0),
         'A2 maps: oracle table vs reference, learned part',
         'Where the representation itself departs from the reference: |difference| next to the noise standard deviation of that difference, '
         'on the package scale M. The difference clearly exceeds the noise.'),
        ('a3_eval_rel_l1_by_step_bmw27_and_lr3_four_arms_two_seeds_with_progress_thresholds.png',
         lambda p: fig_a3_curves(p, 'rel_l1', 'A3: rel L1 on independent EVAL targets (2 x 512 spp of the training sources) by step; '
                                 'green = frozen progress threshold, dashed = zero output', 'rel L1 vs EVAL target'),
         'A3: EVAL rel L1 by step', 'L1 requires every component at or below its threshold and 0.5 <= prediction / target <= 2 at step 3,000 on both seeds. '
         'BMW27: no arm, with either loss or either target precision, comes near its threshold (PRD 0.99-1.15 whole at 3,000; OWN dead at 1.0). '
         'LR3: all four arms meet L1 (0.09-0.11 whole).'),
        ('a3_eval_noise_corrected_rel_rmse_by_step_bmw27_and_lr3.png',
         lambda p: fig_a3_curves(p, 'nc_rel_rmse', 'A3: noise-corrected relative RMS error on EVAL by step (1 = no better than the zero output)',
                                 'noise-corrected rel RMSE'),
         'A3: EVAL noise-corrected error by step',
         'Removes the EVAL target noise from numerator and denominator. BMW27 PRD with 1,024-spp targets ends at 0.99 / 1.04 vs 1.16 / 1.14 with '
         'ordinary targets (L2 rule 0.8x: not met); LR3 0.12-0.14.'),
        ('a3_prediction_over_target_by_component_step_3000_eval.png', lambda p: fig_a3_pt(p), 'A3: prediction / target by component',
         'BMW27 PRD under-predicts the global component (0.5-0.6) and slightly over-predicts single; OWN is dead.'),
        ('a3_training_prediction_over_target_by_step_collapse_evidence.png', lambda p: fig_train_pt(p), 'A3: training dynamics (failed evidence)',
         'Training-item prediction / target from the trainer\'s own log. Every BMW27 OWN run reaches the dead state and is stopped at step 1,075 '
         '(WL118B collapse rule), with 1,024-spp targets as well; L4 (collapse driven by supervision noise) is therefore not met.'),
    ]
    for i, part in ((0, 'whole'), (1, 'whole'), (2, 'high')):
        idx = [0, 1, 2] if i != 1 else [3, 4, 5]
        figs.append((f'bmw27_reference_vs_oracle_and_stage_a_checkpoints_{"whole_frame" if part == "whole" else "learned_part"}_and_error_cameras_{idx[0] + 1}_to_{idx[-1] + 1}.png',
                     (lambda idx_, part_: (lambda p: fig_bmw(p, fr, idx_, M, 1.0 if part_ == 'whole' else 8.0, part_)))(idx, part),
                     f'BMW27 renders ({part}), cameras {idx[0] + 1}-{idx[-1] + 1}',
                     'Amendment 2 (descriptive): reference (WL118C Amendment 1, 2 x 8,192 spp), oracle table and the Stage A final checkpoints, '
                     '2 x 256 spp ECRO frames, same seeds as WL118C. Learned part vs reference events 3-96, rel L1 / bias: ' +
                     '; '.join(f'{t} {im["bmw"][t]["HIGH_vs_reference_rel_l1_bias"][0]:.3f} / {pc(im["bmw"][t]["HIGH_vs_reference_rel_l1_bias"][1])}'
                               for t in ['oracle'] + BTAGS) + f'. Error scale M = {M:.3g} ({PCT}th percentile of every BMW27 error panel of the '
                     f'package; maximum {Mmax:.3g}).'))
    figs.append(('bmw27_reference_vs_oracle_and_stage_a_checkpoints_learned_part_and_error_cameras_4_to_6.png',
                 lambda p: fig_bmw(p, fr, [3, 4, 5], M, 8.0, 'high'), 'BMW27 renders (high), cameras 4-6', 'As the previous figure.'))
    figs.append(('lr3_ref65_vs_oracle_f_and_stage_a_checkpoints_gi_and_error.png', lambda p: fig_lr3(p, L, ML, 1.0), 'LR3 renders (control scene)',
                 f'Error scale M = {ML:.3g} ({PCT}th percentile of every LR3 error panel; maximum {MLmax:.3g}). GI rel L1 / bias vs Ref-65: ' +
                 '; '.join(f'{t} {im["lr3"][t]["GI_vs_Ref65_rel_l1_bias"][0]:.3f} / {pc(im["lr3"][t]["GI_vs_Ref65_rel_l1_bias"][1])}' for t in ['oracle_F'] + LTAGS) +
                 '. Step-3,000 checkpoints are 1/8 of the WL114C horizon.'))
    for f, fn, *_ in figs:
        fn(E / f)
    for src, dst in [(R / 'a12_rules.json', 'stage_a_rules_a1_a2.json'), (R / 'a3_rules.json', 'stage_a_rules_a3.json'),
                     (R / 'a2.json', 'stage_a2_oracle_fidelity_statistics.json'),
                     (R / 'auth_bmw.json', 'stage_a0_generator_authentication_bmw27.json'), (R / 'auth_lr3.json', 'stage_a0_generator_authentication_lr3.json'),
                     (R / 'auth_hashes.json', 'stage_a0_checkpoint_and_data_hashes.json')] + \
                    [(R / 'eval' / p.name, 'stage_a3_' + p.name) for p in sorted((R / 'eval').glob('*.json'))] + \
                    [(P / n, 'protocol_' + n) for n in ('stageA_118d.json', 'amendment2_118d.json')]:
        shutil.copy2(src, E / dst)
    for sc in ('bmw', 'lr3'):                             # A1 without the per-light histograms (pooled + loss scales + per-light budgets)
        a = A[sc]
        slim = {'pooled_weighted_by_light_sum_P': a['pooled_weighted_by_light_sum_P'], 'loss_scale': a['loss_scale'],
                'per_light': [{k: v for k, v in x.items() if k != 'comp'} | {'comp': {c: {k: v for k, v in x['comp'][c].items() if k != 'replica_log10_ratio_hist'}
                                                                                       for c in x['comp']}} for x in a['per_light']]}
        (E / f'stage_a1_target_reliability_statistics_{"bmw27" if sc == "bmw" else "lr3"}.json').write_text(json.dumps(slim, indent=1))
    stats = {'bmw27_error_scale_M': M, 'bmw27_error_max': Mmax, 'lr3_error_scale_M': ML, 'lr3_error_max': MLmax,
             'rule': f'M = {PCT}th percentile of |error| luminance pooled over every error panel of the scene (BMW27: whole-frame, learned-part and A2 '
                     'oracle-difference panels), square-root display 0..M (PowerNorm 0.5), magma; values above M saturate'}
    (E / 'render_figure_error_scales.json').write_text(json.dumps(stats, indent=1))
    rows = []
    for sc in ('bmw', 'lr3'):
        d = a3[sc]['detail']
        for arm in ARMS:
            v = d[arm]
            rows.append(f'<tr><td>{"BMW27" if sc == "bmw" else "LR3"}</td><td>{ARMLAB[arm]}</td>'
                        f'<td>{" / ".join("%.3f" % x for x in v["EVAL_whole_rel_l1"])}</td><td>{" / ".join("%.3f" % x for x in v["EVAL_whole_nc_rel_rmse"])}</td>'
                        f'<td>{" / ".join("pass" if x else "<b>fail</b>" for x in v["EVAL_C4form"])}</td>'
                        f'<td>{" / ".join("pass" if x else "<b>fail</b>" for x in v["DEVHP_C4form"])}</td>'
                        f'<td>{" / ".join("yes" if x else "no" for x in v["collapsed"])}</td></tr>')
    fig_html = '\n'.join(f'<figure><img src="{html.escape(f)}" alt="{html.escape(t)}"><figcaption><b>{i + 1}. {html.escape(t)}.</b> '
                         f'{html.escape(c)}</figcaption></figure>' for i, (f, _, t, c) in enumerate(figs))
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL118D Statistical transport learnability and fidelity</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;font-size:14px;line-height:1.45}}
table{{border-collapse:collapse;font-size:12px}} td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}}
.box{{background:#f4f6f8;border:1px solid #ccd;padding:10px 14px}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}}
figcaption{{font-size:13px;margin-top:6px}}
@media print{{@page{{size:A4 landscape;margin:9mm}} body{{max-width:none;margin:0}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:148mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2{{break-after:avoid}} h2.figs{{break-before:page}} h2.figs + figure{{break-before:auto}}}}</style></head><body>
<h1>WL118D &mdash; Statistical transport learnability and fidelity resolution (2026-12-08)</h1>
<div class="box"><b>Outcome.</b> Stage A (diagnostic protocol frozen before evidence) separates target noise, loss contract, learnability and the
representation's own fidelity on BMW27, with LR3 as the control. <b>A1</b>: BMW27 targets carry large finite-variance Monte-Carlo noise
(variance ~ 1 / s) around persistent concentrated transport; the OWN loss prefers near-zero output at every tested budget (64-1,024 spp).
<b>A2</b>: the representation's own oracle table is <b>representation-limited</b> on BMW27's learned part (noise-corrected systematic error
0.62 at 16 x 16 blocks, bias -17 %); explicit events 1-2 are exact. <b>A3</b>: with 16x less target variance (1,024-spp targets) neither
loss learns BMW27 on independent targets; OWN still collapses; LR3 learns under every arm. By the frozen Stage B mapping (<b>M_c</b>:
reliable-target learnability not demonstrated) Stage B <b>stops</b> for an owner decision; no correction was frozen or run; Stages C and D
did not run; nothing is adopted. Renders (Amendment 2) are descriptive.</div>
<h2>A3 learnability (frozen rules; step 3,000; seeds 10202 / 10203)</h2>
<table><tr><th>scene</th><th>arm</th><th>EVAL whole rel L1</th><th>EVAL whole noise-corrected rel RMSE</th><th>L1 form on EVAL</th>
<th>form on DEVHP (L3)</th><th>collapsed</th></tr>{''.join(rows)}</table>
<h2 class="figs">Figures</h2>
{fig_html}
</body></html>"""
    (E / 'index.html').write_text(doc, encoding='utf-8')
    pdf = (E / 'index.pdf').resolve()
    if pdf.exists():
        pdf.unlink()
    udd = Path(os.environ.get('TEMP', '.')) / 'edge_pkg118d'
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={udd}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()], check=True, capture_output=True, timeout=240)
    t0, last = time.time(), -1
    while time.time() - t0 < 300:
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n; time.sleep(3)
    assert pdf.exists() and pdf.stat().st_size > 0, 'PDF not written'
    man = {'worklog': 'docs/worklogs/118D_WORKLOG_STATISTICAL_TRANSPORT_LEARNABILITY_AND_FIDELITY.md',
           'files': {p.name: sha(p) for p in sorted(E.iterdir()) if p.name != 'manifest.json'},
           'error_scale': stats,
           'sources': {'bmw_frames_amd2': {p.name: sha(p) for p in sorted(FR.glob('*.npz'))},
                       'bmw_frames_wl118c_amd1': {p.name: sha(p) for p in sorted(FR1.glob('*.npz')) if p.name.startswith(('reference', 'oracle'))},
                       'lr3_readouts_amd2': {p.name: sha(p) for p in sorted(LR.glob('*_spp512_h*.npz'))},
                       'wl114c_oracle_F': {f'oracle_F_spp512_h{h}.npz': sha(W114 / f'oracle_F_spp512_h{h}.npz') for h in (0, 1)},
                       'ref65': {'path': str(REF65), 'sha256': sha(REF65)},
                       'a2_maps': sha(R / 'a2_maps.npz'),
                       'steps': {d.name: sha(d / 'steps.jsonl') for d in sorted((R / 'runs').iterdir())}}}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('PACKAGE', E, len(man['files']), 'files; M bmw', M, 'lr3', ML)


if __name__ == '__main__':
    main()
