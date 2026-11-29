"""WL114B summary: collapse counts per variant / depth, V0 mechanism timeline, figures.
  python summ114b.py RESULTS_DIR OUT_EVAL_DIR -> RESULTS_DIR/summary.json + figures"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
VARS = ('V0', 'VEPS', 'VLR', 'VWU', 'VDEN', 'VZERO')
LAB = {'V0': 'original recipe', 'VEPS': 'Adam eps 1e-16', 'VLR': 'peak lr 3e-4', 'VWU': 'warm-up 2,000', 'VDEN': 'loss floor 0.5', 'VZERO': 'zero-target cells excluded'}
res = {}
for p in sorted(R.glob('result_*.json')):
    d = json.loads(p.read_text()); res[d['run']] = d


def steps(tag):
    return [json.loads(l) for l in open(R / f'steps_{tag}.jsonl')]


summ = {'per_variant': {}, 'runs': {}}
for v in VARS:
    row = {}
    for dep in ('D6', 'F'):
        tags = [f'{dep}_{s}_{v}' for s in range(10202, 10208) if f'{dep}_{s}_{v}' in res]
        col = [res[t]['collapsed'] for t in tags]
        row[dep] = {'runs': len(tags), 'collapsed': int(sum(col)), 'val_whole_rel_l1': [round(res[t]['validation']['whole_rel_l1'], 3) for t in tags]}
    summ['per_variant'][v] = row
for t in res:
    st = steps(t)
    pt = np.array([x['pred_over_target'] for x in st if 'pred_over_target' in x]); sp = np.array([x['step'] for x in st if 'pred_over_target' in x])
    early = sp <= 1000
    rec = {'collapsed': res[t]['collapsed'], 'min_pt_1_1000': float(pt[early].min()), 'step_of_min': int(sp[early][pt[early].argmin()]), 'pt_final': float(pt[-1]),
           'gnorm_final': float(st[-1].get('gnorm', np.nan))}
    for k in ('c', 'a', 'Q', 'P'):
        dead = np.array([x[k][2] for x in st if k in x])
        idx = np.flatnonzero(dead > 0.5)
        rec[f'{k}_dead50_step'] = int(sp[idx[0]]) if len(idx) else None
    zs = [x['patch']['zero_target_loss_share'] for x in st[:60] if 'patch' in x]
    rec['zero_target_loss_share_steps1_60'] = float(np.mean(zs)) if zs else None
    summ['runs'][t] = rec
json.dump(summ, open(R / 'summary.json', 'w'), indent=1)
print(json.dumps(summ['per_variant'], indent=1))
# figure 1: collapse counts
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(VARS))
for i, dep in enumerate(('D6', 'F')):
    ax.bar(x + 0.38 * i, [summ['per_variant'][v][dep]['collapsed'] for v in VARS], 0.38, label=f'{dep} targets', color=('#c06c3e', '#4a6fa5')[i])
ax.set_xticks(x + 0.19); ax.set_xticklabels([LAB[v] for v in VARS], rotation=20); ax.set_ylabel('collapsed runs (of 6 seeds)'); ax.legend()
ax.set_title('WL114B: ECRO on Living Room 3 - collapsed runs per single-variable change (2,000 steps, seeds 10202-10207)')
fig.tight_layout(); fig.savefig(OUT / 'living_room_3_ECRO_training_collapse_count_by_recipe_change.png', dpi=110); plt.close(fig)
# figure 2: V0 timelines
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
for t in [t for t in res if t.endswith('_V0')]:
    st = steps(t); sp = [x['step'] for x in st]; col = 'r' if res[t]['collapsed'] else 'b'
    ax[0, 0].semilogy(sp, [max(x['pred_over_target'], 1e-9) for x in st], col, alpha=.5, lw=1)
    ax[0, 1].plot(sp, [x['c'][2] for x in st], col, alpha=.5, lw=1)
    ax[1, 0].plot(sp, [x['patch']['zero_target_loss_share'] for x in st], col, alpha=.5, lw=1)
    ax[1, 1].semilogy(sp, [max(x['gnorm'], 1e-12) for x in st], col, alpha=.5, lw=1)
for a_, tt in zip(ax.ravel(), ('prediction / target (sum)', 'fraction of c-head outputs < 1e-6', 'loss share of exactly-zero-target cells', 'pre-clip gradient norm')):
    a_.set_title(tt); a_.set_xlabel('training step'); a_.set_xlim(0, 2000)
fig.suptitle('WL114B: original recipe on Living Room 3, all V0 runs (red = collapsed, blue = recovered)')
fig.tight_layout(); fig.savefig(OUT / 'living_room_3_ECRO_original_recipe_collapse_timeline.png', dpi=110); plt.close(fig)
print('figures written')
