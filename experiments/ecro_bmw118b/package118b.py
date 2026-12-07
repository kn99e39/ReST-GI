"""WL118B reviewer package -> evaluation/118B: figures, review JSONs, manifest (sha256), index.html and its PDF.
Run from the repository root with the rest_rt117_venv python (matplotlib) after the probes:
    python experiments/ecro_bmw118b/package118b.py
Reads results/ecro_bmw118b (gitignored) and the historical LR3 VDEN F_10202 step log."""
import hashlib, html, json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

E = Path('evaluation/118B')
R = Path('results/ecro_bmw118b')
PD = R / 'dev' / 'probe_full'
LR3_STEPS = Path('results/ecro_lr3_114c/server/VDEN/F_10202/steps.jsonl')
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
COLLAPSE = 0.05     # collapsed at step s: prediction / target < 0.05 at s (> 25) and < 0.2 at every later logged step (descriptive)
RECOVER = 0.2

VARIANTS = [  # (directory, label, data, change vs the WL114C VDEN F recipe)
    ('train', 'VDEN, target scale k', '12 full-spp items', 'none except the target unit k (k = 122.9)'),
    ('train_VLR', 'VLR recipe', '12 full-spp items', 'existing recipe: lr 3e-4, loss floor 0.05'),
    ('train_ORIG', 'ORIG recipe', '12 full-spp items', 'existing recipe: loss floor 0.05'),
    ('train_mask', 'emitter quad excluded from loss', '12 full-spp items', 'the 1,440 black emitter-quad patches (always-zero target) not in the loss'),
    ('train_warm5000', 'warmup x10', '12 full-spp items', 'warmup 5,000 steps instead of 500'),
    ('train_coord', 'position input normalised to LR3', '12 full-spp items', 'generator position input mapped to LR3 mean / RMS radius (scale 0.578)'),
    ('train_garea', 'global area weights x 0.55', '12 full-spp items', 'global-term area weights x (LR3 / BMW total area)'),
    ('train_Sb', 'single term first (1,000 steps)', '12 full-spp items', 'only the single OWN term for steps 1-1000, then all terms'),
    ('train_Sa', 'global gradient kept out of the trunk', '12 full-spp items', 'global heads fed by a detached trunk'),
    ('train_paths', 'per-path initial gain calibration', '12 full-spp items', 'k = 22.4 and global area weights x 0.039: both paths start at prediction / target = 1'),
]
DEV = [(R / 'dev' / 'train_probe', 'VDEN, no calibration (4-spp dev data)', '3 dev items (4 spp)', 'none'),
       (R / 'dev' / 'train_probe_k', 'VDEN, target scale k (4-spp dev data)', '3 dev items (4 spp)', 'target unit k = 111.3')]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def steps(p):
    return [json.loads(l) for l in open(p)]


def collapse_step(rows):
    for i, r in enumerate(rows):
        if r['step'] > 25 and r['pred_over_target'] < COLLAPSE and all(q['pred_over_target'] < RECOVER for q in rows[i + 1:]):
            return r['step']
    return None


def summary():
    out = []
    for d, label, data, change in [(PD / v[0], *v[1:]) for v in VARIANTS] + DEV:
        rows = steps(d / 'steps.jsonl')
        tp = d / 'training.json'
        tr = json.loads(tp.read_text()) if tp.exists() else None
        out.append({'label': label, 'data': data, 'change_vs_recipe': change, 'steps_run': rows[-1]['step'],
                    'collapse_step': collapse_step(rows), 'final_pred_over_target': rows[-1]['pred_over_target'],
                    'final_validation_whole_rel_l1': tr['validation']['whole_rel_l1'] if tr else None,
                    'train_seconds': tr['train_s'] if tr else None, 'peak_gpu_mib': tr['peak_mib'] if tr else None,
                    'note': None if tr else ('stopped by the 1,800 s probe timeout after step 1,000 (GPU shared with data generation); '
                                             'the step-1000 validation printed whole rel L1 1.0121'),
                    'source': str(d).replace('\\', '/')})
    lr3 = steps(LR3_STEPS)
    out.append({'label': 'LR3 historical run (WL114C VDEN F_10202)', 'data': 'LR3 128 items', 'change_vs_recipe': 'none (reference)',
                'steps_run': lr3[-1]['step'], 'collapse_step': collapse_step([r for r in lr3 if r['step'] <= 1500]),
                'final_pred_over_target': lr3[-1]['pred_over_target'], 'final_validation_whole_rel_l1': None,
                'source': str(LR3_STEPS).replace('\\', '/')})
    return out


def fig_collapse(path):
    fig, ax = plt.subplots(figsize=(11, 6))
    cm = plt.get_cmap('tab10')
    for i, (d, label, *_r) in enumerate(VARIANTS):
        rows = steps(PD / d / 'steps.jsonl')
        x = [r['step'] for r in rows if r['step'] <= 1500]; y = [max(r['pred_over_target'], 1e-6) for r in rows if r['step'] <= 1500]
        ax.plot(x, y, color=cm(i), lw=1.4, label='BMW27: ' + label)
    lr3 = [r for r in steps(LR3_STEPS) if r['step'] <= 1500]
    ax.plot([r['step'] for r in lr3], [r['pred_over_target'] for r in lr3], color='black', lw=2.4, label='LR3 historical run (trains)')
    ax.axhline(COLLAPSE, color='grey', ls=':', lw=1); ax.text(1510, COLLAPSE, 'collapse\nthreshold', fontsize=8, va='center')
    ax.set_yscale('log'); ax.set_ylim(1e-6, 20); ax.set_xlim(0, 1500)
    ax.set_xlabel('training step'); ax.set_ylabel('prediction / target (summed over the step\'s item, log)')
    ax.set_title('ECRO training on BMW27: prediction / target over the first 1,500 steps, ten training variants vs the LR3 run')
    ax.legend(fontsize=8, loc='lower left', ncol=2); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_trunk(path):
    d = {k: steps_json(R / 'dev' / 'diag2' / f'{k}.json') for k in ('bmw', 'lr3', 'bmw_coord')}
    lab = {'bmw': 'BMW27', 'lr3': 'LR3', 'bmw_coord': 'BMW27, position input normalised to LR3'}
    col = {'bmw': 'tab:red', 'lr3': 'black', 'bmw_coord': 'tab:orange'}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, rows in d.items():
        x = [r['step'] for r in rows]
        axs[0].plot(x, [r['t3_rms'] for r in rows], color=col[k], label=lab[k])
        axs[1].plot(x, [r['pre_c'][2] for r in rows], color=col[k], label=lab[k])
        axs[2].plot(x, [max(r['pred_over_target'], 1e-6) for r in rows], color=col[k], label=lab[k])
    axs[0].set_ylabel('RMS of trunk features after the last message round'); axs[0].set_title('Trunk feature runaway')
    axs[1].set_ylabel('minimum pre-activation of head c (softplus input)'); axs[1].set_title('Head saturation')
    axs[2].set_ylabel('prediction / target (log)'); axs[2].set_yscale('log'); axs[2].set_title('Output')
    for a in axs:
        a.set_xlabel('training step'); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle('Instrumented first 200 steps (identical step to the trainer): BMW27 vs LR3', fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def steps_json(p):
    return json.loads(Path(p).read_text())['steps']


def fig_gains(path, g):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    sc = ['bmw', 'lr3']; names = ['BMW27', 'LR3']; x = np.arange(2); w = .36
    axs[0].bar(x - w / 2, [g[s]['single_pred_over_target'] for s in sc], w, label='single path (first flight): prediction / target', color='tab:blue')
    axs[0].bar(x + w / 2, [g[s]['global_pred_over_target'] for s in sc], w, label='global path (multi-bounce): prediction / target', color='tab:red')
    axs[0].axhline(1, color='grey', ls=':'); axs[0].set_xticks(x, names); axs[0].set_ylabel('summed initial prediction / summed target')
    axs[0].set_title('Initial gain of each path (seeded initial model)'); axs[0].legend(fontsize=8)
    axs[1].bar(x - w / 2, [g[s]['global_share_of_target'] for s in sc], w, label='global share of the target', color='tab:green')
    axs[1].bar(x + w / 2, [g[s]['global_share_of_prediction'] for s in sc], w, label='global share of the initial prediction', color='tab:red')
    axs[1].set_xticks(x, names); axs[1].set_ylim(0, 1); axs[1].set_ylabel('fraction'); axs[1].legend(fontsize=8)
    axs[1].set_title('Where the light is vs where the initial model puts it')
    for a in axs:
        for c in a.containers:
            a.bar_label(c, fmt='%.2f', fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_refs(path):
    ex = json.loads((R / 'scene_v2' / 'export_bmw118b.json').read_text())['cameras']
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.8), gridspec_kw={'hspace': 0.18, 'wspace': 0.04})
    for i, (name, a) in enumerate(zip(ex, axs.flat)):
        z = np.load(R / 'primary' / 'ref_mitsuba' / f'ref_{i:02d}.npz')
        img = np.clip(z['mean'], 0, None)
        srgb = np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(img, 1 / 2.4) - 0.055)
        a.imshow(np.clip(srgb, 0, 1)); a.set_title(f'Blender camera "{name}"', fontsize=9); a.axis('off')
    fig.suptitle('BMW27 as exported, Mitsuba 3.9.1 path tracer, 16,384 spp, 640 x 360 (sRGB, exposure 1, no tone curve)', fontsize=11)
    fig.subplots_adjust(left=.01, right=.99, top=.92, bottom=.01); fig.savefig(path, dpi=120); plt.close(fig)


def fig_gen(path):
    lines = [l.split() for l in open(R / 'primary' / 'logs' / 'gen_main.log') if l.startswith('GEN ')]
    tr = [float(l[3]) for l in lines if l[1] == 'train']
    va = [float(l[3]) for l in lines if l[1] == 'val']
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = ['train item, 64 spp\noriginal event loop', 'val item, 2 x 128 spp\noriginal event loop', 'val item, 2 x 128 spp\nsymbolic loop']
    vals = [float(np.median(tr)), va[0], float(np.median([v for v in va[1:3] + [va[5], va[6]]]))]
    b = ax.bar(labels, vals, color=['tab:grey', 'tab:grey', 'tab:green']); ax.bar_label(b, fmt='%.0f s')
    ax.set_ylabel('seconds per item (uncontended GPU)'); ax.set_title('ECRO training-data generation per item, RTX 5080, N = 20,911 patches')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


FIGS = [
    ('bmw27_mitsuba_path_traced_reference_six_blender_cameras_grid.png', fig_refs,
     'BMW27 as exported to Mitsuba: path-traced references at the six Blender cameras',
     'Visual reference only (glass refracts, the scene\'s emitter quad lights it). ECRO itself cannot be shown: no trained model exists.'),
    ('ecro_training_prediction_over_target_vs_step_ten_bmw27_variants_vs_lr3_lines.png', fig_collapse,
     'Every BMW27 training variant collapses; the LR3 run does not',
     'Prediction / target of the training item at each step (log). All ten BMW27 variants fall below 0.05 within 73-216 steps of '
     'the warmup (or immediately when the global term is switched on) and do not recover.'),
    ('ecro_trunk_feature_rms_and_head_preactivation_first_200_steps_bmw27_vs_lr3_lines.png', lambda p: fig_trunk(p),
     'Mechanism: trunk feature runaway, head saturation, dead output',
     'Both scenes go through the same runaway of the residual message rounds around step 55-90. On LR3 it stops near RMS 3 and the '
     'model recovers; on BMW27 it reaches RMS 9, the softplus inputs fall below -20 and the gradients vanish. Normalising the position '
     'input does not change this.'),
    ('ecro_initial_gain_single_vs_global_path_bmw27_vs_lr3_bars.png', None,
     'Initial gain of the single and global paths, BMW27 vs LR3',
     'At initialisation the BMW27 model sends 85 % of its predicted light through the global path, whose target holds 18 %; '
     'LR3 is the other way round. Balancing the two gains at initialisation (last variant) still collapses.'),
    ('ecro_training_data_generation_seconds_per_item_original_vs_symbolic_loop_bars.png', fig_gen,
     'Training-data generation cost per item',
     'Medians over items run alone on the GPU (train: all 114 items of the last run segment; val original: g000; val symbolic: '
     'g001, g002, g005, g006). The original Python event loop leaves the GPU mostly idle (host-bound); the symbolic loop is '
     'bit-identical and about 6x faster.'),
]


def main():
    E.mkdir(parents=True, exist_ok=True)
    gains = json.loads((R / 'dev' / 'init_path_gains.json').read_text())
    FIGS[3] = (FIGS[3][0], lambda p: fig_gains(p, gains), *FIGS[3][2:])
    for f, fn, *_ in FIGS:
        fn(E / f)
    summ = summary()
    (E / 'training_variants_collapse_summary.json').write_text(json.dumps(summ, indent=1))
    for src, dst in [(R / 'dev' / 'init_path_gains.json', 'initial_path_gains_bmw27_vs_lr3.json'),
                     (PD / 'diag_init.json', 'initial_loss_and_gradient_attribution_bmw27_vs_lr3.json'),
                     (PD / 'train_paths' / 'calibration118b.json', 'per_path_calibration_constants.json'),
                     (R / 'scene_v2' / 'export_bmw118b.json', 'scene_export_shapes_cameras_material_map.json'),
                     (R / 'primary' / 'data' / 'geometry.json', 'ecro_geometry_patches_and_material_spec.json')]:
        shutil.copy2(src, E / dst)
    rows = ''.join(f'<tr><td>{html.escape(s["label"])}</td><td>{html.escape(s["data"])}</td><td>{html.escape(s["change_vs_recipe"])}</td>'
                   f'<td>{s["steps_run"]}</td><td>{s["collapse_step"] if s["collapse_step"] else "no"}</td>'
                   f'<td>{s["final_pred_over_target"]:.3g}</td>'
                   f'<td>{"" if s["final_validation_whole_rel_l1"] is None else "%.3f" % s["final_validation_whole_rel_l1"]}</td></tr>' for s in summ)
    fig_html = '\n'.join(f'<figure><img src="{html.escape(f)}" alt="{html.escape(t)}"><figcaption><b>{html.escape(t)}.</b> '
                         f'{html.escape(c)}</figcaption></figure>' for f, _, t, c in FIGS)
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL118B BMW27 with ECRO: training collapse</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;font-size:14px;line-height:1.45}}
table{{border-collapse:collapse;font-size:12px}} td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top}}
.box{{background:#f4f6f8;border:1px solid #ccd;padding:10px 14px}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}}
figcaption{{font-size:13px;margin-top:6px}}
@media print{{@page{{size:A4 landscape;margin:10mm}} body{{max-width:none;margin:0}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:150mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2{{break-after:avoid}} h2.figs{{break-before:page}} h2.figs + figure{{break-before:auto}}}}</style></head><body>
<h1>WL118B &mdash; BMW27 with the WL114C ECRO and denoiser U: training collapse (2026-12-07)</h1>
<div class="box"><b>Outcome.</b> No BMW27 render with ECRO or the denoiser exists: the WL114C ECRO training (VDEN, F depth, seed
10202) collapses to a dead zero-output model on BMW27 in every one of ten training variants tried on 12 full-spp training items,
73-216 steps into the warmup (one variant: right after its global term is switched on at step 1,000). The LR3 run of the same recipe passes through the same transient and recovers. The batch was
closed at this point by the owner's decision; the denoiser stage (U) was not reached. Training time could therefore not be
measured; the probes give 0.35 s per step on the RTX 5080 (24,000 steps would be about 2.3 h).</div>
<h2>What was run</h2>
<p>Scene: Blender bmw27_gpu.blend exported to Mitsuba (142 shapes, 699,780 triangles; floor cropped to 18 x 16 m; world light and
headlight emission removed; the 11.7 x 7 m emitter quad kept; glass kept). ECRO patching N = 20,911 (paint, floor, tyres, interior,
glass, emitter quad, other). Training data: the unchanged WL114A generator, 128 train items (4 point lights each, 64 spp), 16 val,
1 test. Generation ran on the original event loop for all train items and val g000, then on a bit-identical symbolic loop
(Dr.Jit while_loop; verified every bucket rel L1 0.0).</p>
<h2>Training variants</h2>
<p>Collapse step = first step after 25 with prediction / target below {COLLAPSE} that is never followed by a value above {RECOVER}
(descriptive; LR3 is evaluated over its first 1,500 steps). Validation rel L1 = 1.0 means a zero output.</p>
<table><tr><th>variant</th><th>data</th><th>change vs WL114C VDEN F</th><th>steps</th><th>collapse step</th><th>final pred / target</th><th>val whole rel L1</th></tr>{rows}</table>
<h2 class="figs">Figures</h2>
{fig_html}
</body></html>"""
    (E / 'index.html').write_text(doc, encoding='utf-8')
    pdf = (E / 'index.pdf').resolve()
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', (E / 'index.html').resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)
    man = {'worklog': 'docs/worklogs/118B_WORKLOG_BMW27_ECRO_TRAINING_COLLAPSE.md', 'collapse_threshold_pred_over_target': COLLAPSE,
           'files': {p.name: sha(p) for p in sorted(E.iterdir()) if p.name != 'manifest.json'},
           'sources': {'lr3_steps': {'path': str(LR3_STEPS).replace('\\', '/'), 'sha256': sha(LR3_STEPS)},
                       'probe_steps': {v[0]: sha(PD / v[0] / 'steps.jsonl') for v in VARIANTS},
                       'mitsuba_references': {f'ref_{i:02d}.npz': sha(R / 'primary' / 'ref_mitsuba' / f'ref_{i:02d}.npz') for i in range(6)}},
           'error_scale': 'no error maps in this package (no ECRO render exists)'}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('PACKAGE', E, len(man['files']), 'files')


if __name__ == '__main__':
    main()
