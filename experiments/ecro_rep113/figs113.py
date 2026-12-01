"""WL113 (Denoise_Reconstructor) reviewer figures and tables (descriptive only; reads Stage B / C outputs, changes nothing).

python figs113.py OUTDIR      (run where results/ecro_rep113 lives; LabServer69)
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stageC113 as SC  # noqa: E402  (Atrous, masks; imports core113)
K = SC.K
B = K.OUT / 'stageB'; C = K.OUT / 'stageC'
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
OPC = {'K_geo': '#1f77b4', 'K_iso': '#ff7f0e'}
ARMC = {'ECRO': '#2ca02c', 'GENERIC': '#9467bd', 'PERFECT_GI_diag': '#7f7f7f', 'H_ECRO': '#8c564b', 'CORRUPT': '#d62728'}
W = json.loads((C / 'witness.json').read_text()); TAGS = list(W)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})


def ratio(t, spp, op, a, b, mk='all', q='rel_mse'):
    r = W[t]['spp'][str(spp)][op]
    if mk not in r[a] or mk not in r[b] or r[b][mk][q] <= 0:
        return None
    return r[a][mk][q] / r[b][mk][q]


def ldr(x):
    return np.clip(np.clip(x, 0, None) ** (1 / 2.2), 0, 1)


# ------------------------------------------------------------------ witness per view (decision figure)
fig, ax = plt.subplots(figsize=(7.2, 2.6))
x = np.arange(len(TAGS))
for k, op in enumerate(('K_geo', 'K_iso')):
    ax.bar(x + (k - 0.5) * 0.38, [ratio(t, 4, op, 'ECRO', 'DIRECT') for t in TAGS], 0.36, color=OPC[op],
           label=f'{op} ({"CT-AK 17x17, geometry edge stopping" if op == "K_geo" else "isotropic 17x17"})')
ax.axhline(1.0, color='k', lw=0.8); ax.axhline(0.90, color='k', lw=0.6, ls=':')
ax.set_xticks(x); ax.set_xticklabels([t.replace('SEQ_C_independent_', 'SEQ_C_') for t in TAGS], rotation=30, ha='right')
ax.set_ylabel('rel. MSE  P + K(X - P)  /  K(X)')
ax.set_title('Stage C witness at 4 spp: ECRO GI prior vs direct filtering (development views; dotted = 0.90 rule)')
ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(OUT / 'witness_views.png', dpi=150); plt.close(fig)

# ------------------------------------------------------------------ medians vs spp, every arm
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, op in zip(axs, ('K_geo', 'K_iso')):
    for a in ('ECRO', 'GENERIC', 'PERFECT_GI_diag', 'CORRUPT'):
        ys = [np.median([ratio(t, s, op, a, 'DIRECT') for t in TAGS]) for s in (1, 2, 4, 8)]
        ax.plot([1, 2, 4, 8], ys, 'o-', color=ARMC[a], ms=3, lw=1, label=a.replace('_diag', ' (diagnostic)'))
    ys = [np.median([ratio(t, s, op, 'H_ECRO', 'H_DIRECT') for t in TAGS]) for s in (1, 2, 4, 8)]
    ax.plot([1, 2, 4, 8], ys, 's--', color=ARMC['H_ECRO'], ms=3, lw=1, label='historical WL100 prior (own target)')
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(['1', '2', '4', '8'])
    ax.axhline(1.0, color='k', lw=0.8); ax.axhline(0.90, color='k', lw=0.6, ls=':')
    ax.set_title(op); ax.set_xlabel('spp')
axs[0].set_ylabel('median rel. MSE ratio vs direct K(X)')
axs[1].legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(OUT / 'witness_spp.png', dpi=150); plt.close(fig)

# ------------------------------------------------------------------ regions
REG = ('all', 'silhouette', 'material_boundary', 'sss_interior', 'contact', 'patch_seam', 'interior_nonseam')
fig, ax = plt.subplots(figsize=(7.2, 2.6))
x = np.arange(len(REG))
for k, op in enumerate(('K_geo', 'K_iso')):
    med = []
    for mk in REG:
        v = [r for r in (ratio(t, 4, op, 'ECRO', 'DIRECT', mk) for t in TAGS) if r is not None]
        med.append(np.median(v) if v else np.nan)
    ax.bar(x + (k - 0.5) * 0.38, med, 0.36, color=OPC[op], label=op)
ax.set_yscale('log'); ax.axhline(1.0, color='k', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(REG, rotation=20, ha='right'); ax.set_ylabel('median ECRO / DIRECT rel. MSE (4 spp)')
ax.set_title('Region view of the witness (contact / material-boundary regions are small; see tables.md for counts)')
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / 'witness_regions.png', dpi=150); plt.close(fig)

# ------------------------------------------------------------------ prior / residual maps and deterministic fixed-K bias
import torch  # noqa: E402
for tag in ('F3_W1', 'F1_W0'):
    z = np.load(C / f'ref_{tag}.npz'); pz = np.load(C / f'prior_{tag}.npz')
    gd = {k[2:]: pz[k] for k in pz.files if k.startswith('g_')}
    L = {g: (sum(z[f'A_{k}'] for k in ks) + sum(z[f'B_{k}'] for k in ks)).astype(np.float64) / 2
         for g, ks in (('dir', ('e1',)), ('gi', ('e2', 'CAR1')))}
    P, Px, Pq = pz['P_CAR1'].astype(np.float64), pz['P_CAR1x'].astype(np.float64), pz['P_Bq1'].astype(np.float64)
    op = SC.Atrous(gd, 3, True, torch, torch.device('cpu'))
    tt = lambda a: torch.as_tensor(np.moveaxis(a, -1, 0), dtype=torch.float32)
    bk = lambda R: np.moveaxis((op(tt(R)) - tt(R)).numpy(), 0, -1)
    lum = lambda a: a @ np.array([0.2126, 0.7152, 0.0722])
    s = max(np.percentile(lum(L['gi']), 99), 1e-6)
    res = lum(L['gi'] - P); bd = np.abs(lum(bk(L['gi']))); bp = np.abs(lum(bk(L['gi'] - P)))
    panels = [('X_gi reference (e2 + HIGH)', ldr(L['gi'] / s), None), ('ECRO GI prior P (CAR1 at event 1)', ldr(P / s), None),
              ('corrupted prior (within-shape permutation)', ldr(Px / s), None),
              ('residual L - P (luminance)', res / s, 'RdBu_r'),
              ('|K_geo(L) - L|  direct-filter bias', bd / s, 'magma'), ('|K_geo(L-P) - (L-P)|  prior-relative bias', bp / s, 'magma'),
              ('X_dir reference (e1)', ldr(L['dir'] / s), None), ('direct prior Bq (coarse)', ldr(Pq / s), None)]
    fig, axs = plt.subplots(2, 4, figsize=(9.6, 5.0))
    vb = max(np.percentile(bd / s, 99.5), np.percentile(bp / s, 99.5), 1e-6); vr = max(np.percentile(np.abs(res / s), 99.5), 1e-6)
    for ax, (ti, im, cm) in zip(axs.ravel(), panels):
        if cm is None:
            ax.imshow(im)
        elif cm == 'RdBu_r':
            h = ax.imshow(im, cmap=cm, vmin=-vr, vmax=vr); fig.colorbar(h, ax=ax, fraction=0.046)
        else:
            h = ax.imshow(im, cmap=cm, vmin=0, vmax=vb); fig.colorbar(h, ax=ax, fraction=0.046)
        ax.set_title(ti, fontsize=7); ax.axis('off')
    fig.suptitle(f'{tag}: prior, residual and the deterministic fixed-operator bias term (T_ECRO reference, 16,384 spp; '
                 f'scale = 99th pct of X_gi)', fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f'maps_{tag}.png', dpi=130); plt.close(fig)

# ------------------------------------------------------------------ tables
def med(xs):
    xs = [x for x in xs if x is not None]
    return f'{np.median(xs):.3f}' if xs else 'n/a'


lines = ['# WL113 (Denoise_Reconstructor) tables', '', '## Stage B (LabServer69 RTX 3090, Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.3.1)', '',
         '| check | result |', '|---|---|']
for name in ('ident', 'smoke', 'prefix', 'prefix_r2', 'prefix_r3', 'tables', 'streams', 'cycle', 'cycle_a1', 'edit'):
    p = B / f'{name}.json'
    if p.exists():
        j = json.loads(p.read_text()); lines.append(f'| {name} | pass = {j.get("pass")} |')
lines += ['', '## Stage C witness (development views, medians over 11 views)', '',
          '| operator | spp | ECRO/DIRECT | bias^2 ratio | GENERIC/DIRECT | PERFECT(diag)/DIRECT | CORRUPT/ECRO | H_ECRO/H_DIRECT | DIRECT rel. MSE | RAW rel. MSE |',
          '|---|---|---|---|---|---|---|---|---|---|']
for op in ('K_geo', 'K_iso'):
    for s in (1, 2, 4, 8):
        lines.append(f'| {op} | {s} | {med([ratio(t, s, op, "ECRO", "DIRECT") for t in TAGS])} | '
                     f'{med([ratio(t, s, op, "ECRO", "DIRECT", q="bias2") for t in TAGS])} | {med([ratio(t, s, op, "GENERIC", "DIRECT") for t in TAGS])} | '
                     f'{med([ratio(t, s, op, "PERFECT_GI_diag", "DIRECT") for t in TAGS])} | {med([ratio(t, s, op, "CORRUPT", "ECRO") for t in TAGS])} | '
                     f'{med([ratio(t, s, op, "H_ECRO", "H_DIRECT") for t in TAGS])} | '
                     f'{med([W[t]["spp"][str(s)][op]["DIRECT"]["all"]["rel_mse"] for t in TAGS])} | {med([W[t]["spp"][str(s)][op]["RAW"]["all"]["rel_mse"] for t in TAGS])} |')
lines += ['', '## Stage C witness per view (4 spp, ECRO / DIRECT rel. MSE)', '', '| view | K_geo | K_iso | bias^2 ratio (K_geo) | contact px | SSS-interior ratio (K_geo) |', '|---|---|---|---|---|---|']
for t in TAGS:
    lines.append(f'| {t} | {ratio(t, 4, "K_geo", "ECRO", "DIRECT"):.3f} | {ratio(t, 4, "K_iso", "ECRO", "DIRECT"):.3f} | '
                 f'{ratio(t, 4, "K_geo", "ECRO", "DIRECT", q="bias2"):.3f} | {W[t]["masks_n"]["contact"]} | '
                 f'{(ratio(t, 4, "K_geo", "ECRO", "DIRECT", "sss_interior") or float("nan")):.3f} |')
lines += ['', '## Regions (4 spp, median ECRO / DIRECT rel. MSE)', '', '| region | K_geo | K_iso | views scored |', '|---|---|---|---|']
for mk in REG:
    g = [ratio(t, 4, 'K_geo', 'ECRO', 'DIRECT', mk) for t in TAGS]; i = [ratio(t, 4, 'K_iso', 'ECRO', 'DIRECT', mk) for t in TAGS]
    lines.append(f'| {mk} | {med(g)} | {med(i)} | {sum(x is not None for x in g)} |')
lines += ['', '## Residual structure (references; medians; energies relative to mean |L_gi|^2)', '',
          '| prior | residual energy | nd all | nd seam | nd inner | prior nd seam | target nd seam | HF fraction | fixed-K bias^2 K_geo | K_iso |', '|---|---|---|---|---|---|---|---|---|---|']
for k in ('zero', 'ECRO', 'CORRUPT', 'HIST'):
    q = lambda f: med([f(W[t]['structure'][k]) for t in TAGS])
    lines.append(f'| {k} | {q(lambda s: s["energy"])} | {q(lambda s: s["nd_all"])} | {q(lambda s: s["nd_seam"])} | {q(lambda s: s["nd_inner"])} | '
                 f'{q(lambda s: s["prior_nd_seam"])} | {q(lambda s: s["target_nd_seam"])} | {q(lambda s: s["hf_fraction"])} | '
                 f'{q(lambda s: s["bias2_K_geo"]["all"])} | {q(lambda s: s["bias2_K_iso"]["all"])} |')
lines += ['', '## Verdict', '', '```', (C / 'verdict_C.json').read_text().strip(), '```', '']
(OUT / 'tables.md').write_text('\n'.join(lines) + '\n')

# ------------------------------------------------------------------ evidence hashes
ev = {}
for d in (B, C):
    for p in sorted(d.glob('*')):
        if p.is_file():
            ev[str(p.relative_to(K.OUT))] = hashlib.sha256(p.read_bytes()).hexdigest()
(OUT / 'evidence_sha256.json').write_text(json.dumps(ev, indent=1, sort_keys=True) + '\n')
print('FIGS', OUT, len(ev), 'evidence files hashed')
