"""WL117 reviewer figures (the brief's 12 required artefacts) + report117.json (tables used by the Worklog).

  python fig117.py RESULTS_ROOT EVAL_DIR          RESULTS_ROOT = results/ecro_rt117 (local/, dev69/), EVAL_DIR = evaluation/117
Every timing is a median over the protocol repetitions on the local RTX 5080 primary phase (Amendment 1) unless labelled; B0 = the
WL101 LabServer69 RTX 3090 historical numbers (other hardware, labelled). Error maps use ONE absolute scale over all maps (repository
rule: no per-image normalisation).
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
EXP = Path(__file__).resolve().parent
L = R / 'local'
A = json.loads((L / 'analysis117.json').read_text())
P = A['prim']
PROF = json.loads((L / 'dev' / 'prof117_lr3.json').read_text())
FD = json.loads((L / 'figdata' / 'figdata117.json').read_text())
CA = json.loads((L / 'figdata' / 'contention_artefact_full.json').read_text())
REPN = json.loads((L / 'prim' / 'rep_new.json').read_text())
REPO_ = json.loads((L / 'prim' / 'rep_orig.json').read_text())
OBJ = (10, 15, 20)
C = {'B1_orig364': '#8c8c8c', 'B1': '#5a5a5a', 'B2': '#c97b2a', 'B3': '#2f6db5', 'B0': '#a33a3a', 'A_sel': '#7a4f9a',
     'B_sel': '#d9a441', 'B_full': '#c97b2a', 'B3_sel': '#77a6d9', 'B3_full': '#2f6db5'}
FIG = []
REP = {}


def save(fig, name, title):
    fig.suptitle(title, fontsize=11)
    fig.savefig(OUT / name, dpi=130, bbox_inches='tight'); plt.close(fig); FIG.append(name)


def objlines(ax, vertical=False):
    for v, ls in zip(OBJ, (':', '--', '-.')):
        (ax.axvline if vertical else ax.axhline)(v, color='#444', lw=0.8, ls=ls)
    ax.text(0.995, 0.99, 'objectives: 10 (:) / 15 (--) / 20 (-.) ms', transform=ax.transAxes, ha='right', va='top', fontsize=7, color='#444')


lr3 = P['lr3']
OPS = ['static_1spp', 'source_update_1spp', 'full_recompute_1spp', 'static_4spp', 'source_update_4spp', 'full_recompute_4spp']
REP['lr3'] = {m: {op: {k: lr3[m]['ops'][op][k] for k in ('median_ms', 'p95_ms', 'p99_ms', 'max_ms', 'n', 'cold_ms', 'peak_alloc_mib', 'speedup_vs_B1')}
                  for op in OPS} | {'init_total_ms': lr3[m]['init']['init_total_ms'], 'mitsuba': lr3[m]['mitsuba']} for m in lr3}

# ------------------------------------------------------------------ 1. before / after runtime breakdown
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
modes = ['B1_orig364', 'B1', 'B2', 'B3']
x = np.arange(len(OPS)); w = 0.2
for i, m in enumerate(modes):
    v = [lr3[m]['ops'][op]['median_ms'] for op in OPS]
    b = ax[0].bar(x + (i - 1.5) * w, v, w, color=C[m], label={'B1_orig364': 'B1 reference, original stack (Mitsuba 3.6.4)', 'B1': 'B1 reference, WL117 stack',
                                                         'B2': 'B2 common runtime (frozen Dr.Jit, GPU source / hand-off)', 'B3': 'B3 = B2 + gen117 (compiled heads, CUDA graph)'}[m])
    if m in ('B1', 'B3'):
        for xx, vv in zip(x + (i - 1.5) * w, v):
            ax[0].text(xx, vv * 1.08, f'{vv:.3g}', ha='center', fontsize=6.5, rotation=90)
ax[0].set_yscale('log'); ax[0].set_ylim(0.4, 2000); ax[0].set_xticks(x); ax[0].set_xticklabels([o.replace('_', '\n') for o in OPS], fontsize=7.5)
ax[0].set_ylabel('median latency to valid device output [ms] (log)'); objlines(ax[0])
ax[0].legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2)
ax[0].set_title('F2 Living Room 3, VDEN F_10202, 640 x 360 (N = 8,051)', fontsize=9)
S = P['scene86']
arms = [('V_SSS_TOUR_A_sel_r1', 'A_sel\n(WL101 arm A)'), ('V_SSS_TOUR_B_sel_r1', 'B_sel\n(WL101)'),
        ('V_SSS_TOUR_B_full', 'B_full\n(WL101)'), ('V_SSS_TOUR_B3_sel', 'B3_sel'), ('V_SSS_TOUR_B3_full', 'B3_full')]
parts = ['geometry_update', 'relation_update', 'lights', 'source', 'generator_apply', 'table_handoff', 'table_upload', 'frame']
pc = dict(zip(parts, ['#9ecae1', '#3182bd', '#c7e9c0', '#31a354', '#e6550d', '#fdae6b', '#fdd0a2', '#756bb1']))
seen = set()
for j, (k, lab) in enumerate(arms):
    bot = 0
    for p_ in parts:
        v = S[k]['parts_median_ms'].get(p_, 0)
        if v:
            ax[1].bar(j, v, 0.6, bottom=bot, color=pc[p_], label=p_ if p_ not in seen else None); bot += v; seen.add(p_)
    tot = S[k]['dynamic_frame_ms']['512x1']['median']
    ax[1].text(j, bot + 0.6, f'{tot:.2f}', ha='center', fontsize=8)
b0 = A['prim']['scene86_B0']
for j, k in ((0, 'V_SSS_TOUR_A_sel_r1'), (1, 'V_SSS_TOUR_B_sel_r1'), (2, 'V_SSS_TOUR_B_full_r1')):
    ax[1].plot(j, b0[k]['512x1'], 'x', color=C['B0'], ms=9, mew=2, label='B0: WL101 on LabServer69 RTX 3090' if j == 0 else None)
ax[1].set_xticks(range(len(arms))); ax[1].set_xticklabels([a[1] for a in arms], fontsize=7.5)
ax[1].set_ylabel('dynamic frame [ms], parts = medians'); objlines(ax[1]); ax[1].legend(fontsize=6.5, loc='upper right', bbox_to_anchor=(1, 0.93))
ax[1].set_title('F1 scene86 V_SSS_TOUR (WL100 checkpoint, N = 1,270), 512^2 x 1 spp', fontsize=9)
arms3 = ['OB1', 'B1', 'CAR1']
lbl3 = {'OB1': 'coarse OB1', 'B1': 'dense 4x4 B1', 'CAR1': 'CAR-16 CAR1'}
for j, arm in enumerate(arms3):
    r = REPN['arms'][arm]
    for k_, (kind, dx, col) in enumerate((('B1', -0.18, C['B1']), ('B3', 0.18, C['B3']))):
        g = r[f'{kind}_generator']['median_ms']; t = r[f'{kind}_table_assembly']['median_ms']; f = r[f'{kind}_frame_512_1spp']['median_ms']
        ax[2].bar(j + dx, g, 0.34, color=col, alpha=1.0, label=f'{kind} generator' if j == 0 else None)
        ax[2].bar(j + dx, t, 0.34, bottom=g, color=col, alpha=0.55, hatch='//', label=f'{kind} readout-table assembly' if j == 0 else None)
        ax[2].bar(j + dx, f, 0.34, bottom=g + t, color=col, alpha=0.3, label=f'{kind} frame 512^2 x 1' if j == 0 else None)
        ax[2].text(j + dx, g + t + f + 0.8, f'{g + t + f:.1f}', ha='center', fontsize=7.5)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels([lbl3[a] for a in arms3]); ax[2].set_ylabel('[ms] (stacked medians)')
ax[2].legend(fontsize=6.5); ax[2].set_title('F3 SSS sphere room F0 (N = 1,270): generator + table + frame', fontsize=9)
save(fig, 'wl117_01_runtime_before_after_LR3_scene86_and_F3_representations.png',
     'WL117 runtime before / after (local RTX 5080 primary, uncontended; B0 = historical 3090)')

# ------------------------------------------------------------------ 2. generator substages
GROUPS = [('form factors + gather cache', ['form_factors_and_gather_cache']), ('tokens', ['token_construction']),
          ('message passing (3 rounds, Ft @ msg)', ['message_passing_round0', 'message_passing_round1', 'message_passing_round2']),
          ('global aggregation + token update', ['global_aggregation_round0', 'global_aggregation_round1', 'global_aggregation_round2',
                                                 'token_update_round0', 'token_update_round1', 'token_update_round2']),
          ('directional heads c / a (rows = N x bins)', ['directional_heads_c_a']), ('global heads Q / P', ['global_heads_Q_P']),
          ('dense 4x4 sub-patch head', ['subpatch_head_dense4x4']), ('CAR-16 child head', ['child_head_car16']),
          ('apply (activations, single-flight gather, global)', ['apply_sender_activations', 'apply_single_flight_gather', 'apply_global_response']),
          ('HIGH tables', ['high_table_coarse', 'high_table_dense4x4', 'high_table_car16_children'])]
gcol = plt.cm.tab10(np.arange(len(GROUPS)))


def grouped(d):
    return [sum(d.get(k, 0.0) for k in ks) for _, ks in GROUPS]


fig, ax = plt.subplots(1, 2, figsize=(18, 6.2), gridspec_kw={'width_ratios': [1.15, 1], 'wspace': 0.42})
rows = [('original model86 code', PROF['generator_substages_original']), ('gen117 (split, cached gather, compiled)', PROF['generator_substages_gen117']),
        ('gen117 + exact sparse Ft (CSR)', PROF['generator_substages_gen117_sparse']), ('gen117 without first-layer split', PROF['generator_substages_gen117_nosplit']),
        ('gen117 + row chunking', PROF['generator_substages_gen117_chunk'])]
for i, (lab, d) in enumerate(rows):
    left = 0
    for g, v, c in zip(GROUPS, grouped(d), gcol):
        if v > 0:
            ax[0].barh(i, v, left=left, color=c, label=g[0] if i == 0 else None); left += v
    ax[0].text(left + 0.1, i, f'{d["_total"]:.2f} ms', va='center', fontsize=8)
ax[0].set_yticks(range(len(rows))); ax[0].set_yticklabels([r[0] for r in rows], fontsize=8); ax[0].invert_yaxis()
ax[0].set_xlabel('CUDA-event substage time [ms] (instrumented run, local dev phase)'); ax[0].set_xlim(0, 16)
from matplotlib.patches import Patch  # noqa: E402
fig.legend([Patch(color=c) for c in gcol], [g[0] for g in GROUPS], fontsize=7.5, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.08))
ax[0].set_title('F2 LR3 VDEN F_10202 generator + apply (N = 8,051)', fontsize=9)
rr = []
for arm in arms3:
    rr.append((f'{lbl3[arm]}: original', REPN['arms'][arm]['profile_original'])); rr.append((f'{lbl3[arm]}: gen117', REPN['arms'][arm]['profile_gen117']))
for i, (lab, d) in enumerate(rr):
    left = 0
    for g, v, c in zip(GROUPS, grouped(d), gcol):
        if v > 0:
            ax[1].barh(i, v, left=left, color=c); left += v
    ax[1].text(left + 0.1, i, f'{d["_total"]:.2f} ms', va='center', fontsize=8)
ax[1].set_yticks(range(len(rr))); ax[1].set_yticklabels([r[0] for r in rr], fontsize=8); ax[1].invert_yaxis()
ax[1].set_xlabel('CUDA-event substage time [ms] (instrumented, local primary)'); ax[1].set_title('F3 representations on F0 (N = 1,270)', fontsize=9)
save(fig, 'wl117_02_generator_substage_breakdown_original_vs_gen117.png', 'WL117 generator substages before / after (exact re-organisation; same weights)')
REP['generator_substages'] = {'LR3': {lab: dict(zip([g[0] for g in GROUPS], grouped(d))) | {'_total': d['_total']} for lab, d in rows},
                              'F3': {lab: dict(zip([g[0] for g in GROUPS], grouped(d))) | {'_total': d['_total']} for lab, d in rr}}

# ------------------------------------------------------------------ 3. optimisation attribution table
m = lambda mode, op='full_recompute_1spp': lr3[mode]['ops'][op]['median_ms']
s86 = lambda k: S[k]['dynamic_frame_ms']['512x1']['median']
po, pg = PROF['generator_substages_original'], PROF['generator_substages_gen117']
ATTR = [
    ('Common runtime (B1 -> B2): frozen Dr.Jit programs, GPU-resident relation, GPU source reduction, DLPack hand-off, image on GPU',
     f'LR3 static {m("B1","static_1spp"):.2f} -> {m("B2","static_1spp"):.2f}; source {m("B1","source_update_1spp"):.1f} -> {m("B2","source_update_1spp"):.2f}; full {m("B1"):.1f} -> {m("B2"):.2f} ms',
     'QUALIFIED (shared)', 'A'),
    ('  of which dr.freeze (B3 no-graph, freeze on vs off)',
     f'static {m("B3_nograph_eager","static_1spp"):.2f} -> {m("B3_nograph","static_1spp"):.2f}; source {m("B3_nograph_eager","source_update_1spp"):.2f} -> {m("B3_nograph","source_update_1spp"):.2f}; full {m("B3_nograph_eager"):.2f} -> {m("B3_nograph"):.2f} ms',
     'QUALIFIED', 'A'),
    ('gen117 exact re-organisation: mask-free scatter form factors, cached gather indices',
     f'form factors + gather cache {po["form_factors_and_gather_cache"]:.2f} -> {pg["form_factors_and_gather_cache"]:.2f}; single-flight gather {po["apply_single_flight_gather"]:.2f} -> {pg["apply_single_flight_gather"]:.2f} ms', 'QUALIFIED', 'A'),
    ('gen117 first-layer split by linearity (patch term + bin term)',
     f'heads c/a {PROF["generator_substages_gen117_nosplit"]["directional_heads_c_a"]:.2f} (no split) -> {pg["directional_heads_c_a"]:.2f} ms (profile)', 'QUALIFIED', 'A'),
    ('torch.compile of head rows (fp32 cuBLAS + Triton-fused epilogues; TF32 off)',
     f'LR3 full {m("B3_nocompile"):.2f} -> {m("B3"):.2f} ms (both with CUDA graph); scene86 {s86("V_SSS_TOUR_B3_full_nocompile"):.2f} -> {s86("V_SSS_TOUR_B3_full"):.2f}', 'QUALIFIED', 'A'),
    ('CUDA-graph replay of generator + apply',
     f'LR3 full {m("B3_nograph"):.2f} (no graph) vs {m("B3"):.2f} (graph): no gain at N = 8,051; scene86 {s86("V_SSS_TOUR_B3_full_nograph"):.2f} -> {s86("V_SSS_TOUR_B3_full"):.2f} (launch-bound)',
     'QUALIFIED (benefit only at small N)', 'A'),
    ('Exact sparse Ft (CSR SpMM message passing)',
     f'LR3 full {m("B3_sparse"):.2f} vs dense {m("B3_nograph"):.2f} ms: 3 rounds {sum(PROF["generator_substages_gen117"][f"message_passing_round{i}"] for i in range(3)):.2f} -> {sum(PROF["generator_substages_gen117_sparse"][f"message_passing_round{i}"] for i in range(3)):.2f} ms but CSR build adds {PROF["generator_substages_gen117_sparse"]["form_factors_and_gather_cache"] - pg["form_factors_and_gather_cache"]:.2f} ms',
     'REJECTED as default (slower at LR3)', 'D (CSR build)'),
    ('Row chunking of head evaluation (2^17 rows)', f'LR3 full {m("B3_chunk"):.2f} vs {m("B3_nograph"):.2f} ms; lowers generator peak memory (profile {PROF["generator_peak_mib_gen117_chunk"]:.0f} vs {PROF["generator_peak_mib_gen117"]:.0f} MiB)',
     'QUALIFIED as memory option (time-neutral)', 'A'),
    ('GPU 4x4 / CAR readout-table assembly (F3)', '; '.join(f'{lbl3[a]} {REPN["arms"][a]["B1_table_assembly"]["median_ms"]:.2f} -> {REPN["arms"][a]["B3_table_assembly"]["median_ms"]:.2f} ms' for a in arms3), 'QUALIFIED', 'A'),
    ('Frozen frame program (F3)', '; '.join(f'{lbl3[a]} {REPN["arms"][a]["B1_frame_512_1spp"]["median_ms"]:.1f} -> {REPN["arms"][a]["B3_frame_512_1spp"]["median_ms"]:.2f} ms' for a in arms3), 'QUALIFIED', 'A'),
    ('Remaining: directional heads c/a (+ dense 4x4 / CAR child heads)', f'LR3 {pg["directional_heads_c_a"]:.2f} of {pg["_total"]:.2f} ms generator; dense 4x4 head {REPN["arms"]["B1"]["profile_gen117"]["subpatch_head_dense4x4"]:.2f}, CAR child head {REPN["arms"]["CAR1"]["profile_gen117"]["child_head_car16"]:.2f} ms (F0)',
     'NOT REMOVED', 'B (rows = patches x bins x sub-cells); fused-MLP kernel untested = D'),
    ('Remaining: dense N^2 form factors / message passing', 'generator exponent ~1.2 over N 1,270-11,430 (Fig. 4); dense Ft 259 MB at LR3 vs CSR ~11 MB', 'NOT REMOVED', 'C (dense all-pairs operator) / D (cheap exact sparse build)'),
    ('Remaining: LR3 cold start (host patch tables 5.5 s), F3 eager edit path (context / rays / descriptors 80-260 ms)', 'see report117.json', 'NOT OPTIMISED', 'D'),
]
import textwrap  # noqa: E402


def wrap_rows(rows, widths):
    out, nl = [], []
    for r_ in rows:
        cells = [textwrap.fill(str(c_), w_) for c_, w_ in zip(r_, widths)]
        out.append(cells); nl.append(max(c_.count('\n') + 1 for c_ in cells))
    return out, nl


def table_fig(rows, labels, colw, chars, title, name, shade=None, fs=7.2):
    cells, nl = wrap_rows(rows, chars)
    h = 0.32 * (sum(nl) + 2) + 0.8
    fig, ax = plt.subplots(figsize=(18, h)); ax.axis('off')
    tb = ax.table(cellText=cells, colLabels=labels, colWidths=colw, loc='upper center', cellLoc='left', bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False); tb.set_fontsize(fs)
    tot = sum(nl) + 1
    for (r_, c_), cell in tb.get_celld().items():
        cell.set_height((1 if r_ == 0 else nl[r_ - 1]) / tot)
        if r_ == 0:
            cell.set_facecolor('#dde6f2')
        elif shade:
            col = shade(rows[r_ - 1])
            if col:
                cell.set_facecolor(col)
    save(fig, name, title)


table_fig([list(a) for a in ATTR], ['mechanism', 'measured effect (local RTX 5080, medians)', 'status', 'class'], [0.30, 0.43, 0.13, 0.14], [62, 92, 26, 28],
          'WL117 optimisation attribution (classes: A avoidable implementation, B representation, C architecture, D unresolved)',
          'wl117_03_optimisation_attribution_table.png',
          shade=lambda r_: '#f6e0dc' if r_[2].startswith('REJECTED') else ('#f3f0e2' if r_[2].startswith('NOT') else None))
REP['attribution'] = [dict(zip(('mechanism', 'effect', 'status', 'class'), a)) for a in ATTR]

# ------------------------------------------------------------------ 4. / 5. / 6. scaling, memory, sparsity
SC = P['scaling']
Ns = [1270, 2802, 5080, 11430]


def series(arm):
    out = {}
    for k, v in SC.items():
        if v['arm'] == arm:
            out[v['N']] = v
    return out


b3s, bfs = series('B3_full'), series('B_full')
b3s[1270] = {'N': 1270, 'generator_apply_ms': S['V_SSS_TOUR_B3_full']['parts_median_ms']['generator_apply'], 'dynamic_ms': s86('V_SSS_TOUR_B3_full'),
             'torch_peak_mib': S['V_SSS_TOUR_B3_full']['memory']['torch_peak_mib'], 'relation_ms': S['V_SSS_TOUR_B3_full']['parts_median_ms']['relation_update']}
bfs[1270] = {'N': 1270, 'generator_apply_ms': S['V_SSS_TOUR_B_full']['parts_median_ms']['generator_apply'], 'dynamic_ms': s86('V_SSS_TOUR_B_full'),
             'torch_peak_mib': S['V_SSS_TOUR_B_full']['memory']['torch_peak_mib'], 'relation_ms': S['V_SSS_TOUR_B_full']['parts_median_ms']['relation_update']}
b0g = {v['N']: v for k, v in SC.items() if k.startswith('B0_')}
b0g[1270] = {'generator_apply_ms': None, 'dynamic_ms': b0['V_SSS_TOUR_B_full_r1']['512x1']}
heads = {v['N']: v['profile_gen117']['directional_heads_c_a'] for v in SC.values() if v['arm'] == 'B3_full' and v.get('profile_gen117')}
gtot = {v['N']: v['profile_gen117']['_total'] for v in SC.values() if v['arm'] == 'B3_full' and v.get('profile_gen117')}
DEV86 = json.loads((L / 'dev' / 'scene86' / 'V_SSS_TOUR_B3_full.json').read_text())          # s = 1 profile (local dev run, deterministic structure)
# (the s = 1 instrumented profile is launch-bound and was taken in the shared dev phase: not used for the substage scaling series)
LR3_GEN = PROF['graph_full_wall_ms_median']                                                      # LR3 generator + apply, CUDA-graph replay (profile run)


def slope(d, n0, n1):
    return float(np.log(d[n1] / d[n0]) / np.log(n1 / n0))


fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
for d, lab, col, key in ((bfs, 'B_full (WL101 runtime, 5080)', C['B_full'], 'generator_apply_ms'), (b3s, 'B3_full (gen117, 5080)', C['B3_full'], 'generator_apply_ms')):
    ns = sorted(d); ax[0].plot(ns, [d[n][key] for n in ns], 'o-', color=col, label=lab)
ns = sorted(n for n in b0g if b0g[n].get('generator_apply_ms')); ax[0].plot(ns, [b0g[n]['generator_apply_ms'] for n in ns], 'x--', color=C['B0'], label='B0 B_full (WL101, 3090)')
ns = sorted(heads); ax[0].plot(ns, [heads[n] for n in ns], 's:', color='#e6550d', label='scene86 gen117 directional heads c/a (profile)')
ax[0].plot(ns, [gtot[n] - heads[n] for n in ns], 'd:', color='#636363', label='scene86 gen117 everything except c/a heads (profile)')
ax[0].plot([8051], [LR3_GEN], '*', ms=14, color='#2f6db5', label='LR3 B3 generator + apply (graph replay; real scene)')
ax[0].plot([8051], [pg['directional_heads_c_a']], '*', ms=11, color='#e6550d', label='LR3 c/a heads (profile)')
ax[0].plot([8051], [pg['_total'] - pg['directional_heads_c_a']], '*', ms=11, color='#636363', label='LR3 except c/a heads (profile)')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('patches N (scene86 synthetic refinement s = 1 / 1.5 / 2 / 3; LR3 = 8,051)')
ax[0].set_ylabel('generator + apply [ms]'); ax[0].legend(fontsize=7)
ex = {'B3_full': slope({n: b3s[n]['generator_apply_ms'] for n in b3s}, 1270, 11430), 'B_full': slope({n: bfs[n]['generator_apply_ms'] for n in bfs}, 1270, 11430),
      'B3_full_5080_11430': slope({n: b3s[n]['generator_apply_ms'] for n in b3s}, 5080, 11430),
      'heads_2802_11430': slope(heads, 2802, 11430), 'non_heads_2802_11430': slope({n: gtot[n] - heads[n] for n in heads}, 2802, 11430),
      'non_heads_5080_11430': slope({n: gtot[n] - heads[n] for n in heads}, 5080, 11430)}
ax[0].set_title('log-log exponents: timed B3 %.2f, B_full %.2f (N 1,270 -> 11,430); profile c/a heads %.2f, rest %.2f (2,802 -> 11,430; rest %.2f over 5,080 -> 11,430)'
                % (ex['B3_full'], ex['B_full'], ex['heads_2802_11430'], ex['non_heads_2802_11430'], ex['non_heads_5080_11430']), fontsize=7.5)
for d, lab, col in ((bfs, 'B_full', C['B_full']), (b3s, 'B3_full', C['B3_full'])):
    ns = sorted(d); ax[1].plot(ns, [d[n]['dynamic_ms'] for n in ns], 'o-', color=col, label=f'{lab} dynamic frame 512^2 x 1 (5080)')
ns = sorted(b0g); ax[1].plot(ns, [b0g[n]['dynamic_ms'] for n in ns], 'x--', color=C['B0'], label='B0 B_full dynamic frame (3090)')
ax[1].plot([8051], [lr3['B3']['ops']['full_recompute_1spp']['median_ms']], '*', ms=13, color='#2f6db5', label='LR3 B3 full recompute 640 x 360 x 1')
ax[1].set_xscale('log'); ax[1].set_yscale('log'); objlines(ax[1]); ax[1].set_xlabel('patches N'); ax[1].set_ylabel('[ms]'); ax[1].legend(fontsize=7)
ax[1].set_title('end-to-end dynamic frame vs N (quality not qualified at s != 1)', fontsize=8)
save(fig, 'wl117_04_generator_and_frame_scaling_vs_patch_count.png', 'WL117 scaling (G): scene86 synthetic patch density, same WL100 checkpoint; LR3 real scene')
REP['scaling'] = {'B3_full': {n: {k: b3s[n].get(k) for k in ('generator_apply_ms', 'dynamic_ms', 'relation_ms', 'torch_peak_mib')} for n in sorted(b3s)},
                  'B_full': {n: {k: bfs[n].get(k) for k in ('generator_apply_ms', 'dynamic_ms', 'relation_ms', 'torch_peak_mib')} for n in sorted(bfs)},
                  'B0_B_full_3090': {n: {k: b0g[n].get(k) for k in ('generator_apply_ms', 'dynamic_ms')} for n in sorted(b0g)},
                  'heads_profile': heads, 'generator_profile_total': gtot, 'exponents': ex,
                  'LR3': {'N': 8051, 'generator_apply_graph_ms': LR3_GEN, 'heads_profile_ms': pg['directional_heads_c_a'], 'generator_profile_total_ms': pg['_total']}}

rs = {v['N']: v['relation_structure'] for v in SC.values() if v.get('relation_structure')}
rs[1270] = DEV86['relation_structure']
rs_lr3 = PROF['relation_structure']
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ns = sorted(n for n in b3s if b3s[n].get('torch_peak_mib')); ax[0].plot(ns, [b3s[n]['torch_peak_mib'] for n in ns], 'o-', color=C['B3_full'], label='B3_full torch peak (timed run)')
ns = sorted(n for n in bfs if bfs[n].get('torch_peak_mib')); ax[0].plot(ns, [bfs[n]['torch_peak_mib'] for n in ns], 'o-', color=C['B_full'], label='B_full torch peak (timed run)')
ng = sorted(n for n, v in SC.items() if False)
pk = {v['N']: v.get('profile_gen117_peak_mib') for v in [json.loads((L / 'prim' / 'scale' / f'{s}_B3_full.json').read_text()) for s in ('s1.5', 's2.0', 's3.0')]}
pk[1270] = DEV86['profile_gen117_peak_mib']
ns = sorted(pk); ax[0].plot(ns, [pk[n] for n in ns], 's--', color='#e6550d', label='scene86 gen117 generator peak (profile run)')
nn = np.array(sorted(set(Ns)), float)
ax[0].plot(nn, nn ** 2 * 4 / 2 ** 20, 'k:', label='dense Ft N^2 x 4 B (scene86)')
ns = sorted(rs); ax[0].plot(ns, [rs[n]['nonzeros_Ft'] * 12 / 2 ** 20 for n in ns], 'g:', marker='^', label='CSR Ft nnz x 12 B (scene86)')
ax[0].plot([8051], [lr3['B3']['ops']['full_recompute_1spp']['peak_alloc_mib']], '*', ms=14, color='#2f6db5', label='LR3 B3 full recompute peak alloc (timed)')
ax[0].plot([8051], [PROF['generator_peak_mib_gen117']], '*', ms=11, color='#e6550d', label='LR3 gen117 generator peak (profile)')
ax[0].plot([8051], [rs_lr3['dense_Ft_bytes'] / 2 ** 20], 'k*', ms=10, label='LR3 dense Ft bytes')
ax[0].plot([8051], [rs_lr3['csr_bytes_est'] / 2 ** 20], 'g*', ms=10, label='LR3 CSR Ft estimate')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('patches N'); ax[0].set_ylabel('[MiB]'); ax[0].legend(fontsize=7, loc='upper left'); ax[0].set_ylim(2, 2e4)
ax[0].set_title('memory vs N (torch allocator; Dr.Jit scene / tables not included)', fontsize=9)
inv = lr3['B3']['persistent_bytes']
ks = list(inv); ax[1].barh(range(len(ks)), [inv[k] / 2 ** 20 for k in ks], color='#6baed6')
for i, k in enumerate(ks):
    ax[1].text(inv[k] / 2 ** 20 + 3, i, f'{inv[k] / 2 ** 20:.1f}', va='center', fontsize=8)
ax[1].set_yticks(range(len(ks))); ax[1].set_yticklabels(ks); ax[1].set_xlabel('persistent state [MiB]')
ax[1].set_title('LR3 B3 resident state inventory (factors / gen cache kept for source reuse)', fontsize=9)
save(fig, 'wl117_05_memory_scaling_and_LR3_resident_state.png', 'WL117 memory scaling (G) and LR3 persistent inventory')
REP['memory'] = {'generator_profile_peak_mib': pk, 'lr3_B3_persistent_bytes': inv,
                 'lr3_peak_alloc_mib': {mm: {op: lr3[mm]['ops'][op]['peak_alloc_mib'] for op in OPS} for mm in ('B1', 'B2', 'B3')}}

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ns = sorted(rs)
nnz_exp = slope({n: rs[n]['nonzeros_Ft'] for n in rs}, 1270, 11430)
ax[0].plot(ns, [rs[n]['nonzeros_Ft'] for n in ns], 'o-', label='scene86: nonzeros of Ft (distinct receiver-sender pairs)')
ax[0].plot(ns, [rs[n]['valid_rays'] for n in ns], 's--', label='scene86: valid relation rays')
ax[0].plot(ns, [n * n for n in ns], 'k:', label='N^2 (dense)')
ax[0].plot([8051], [rs_lr3['nonzeros_Ft']], '*', ms=13, color='C0', label='LR3 nonzeros'); ax[0].plot([8051], [rs_lr3['valid_rays']], '*', ms=11, color='C1', label='LR3 valid rays')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('patches N'); ax[0].legend(fontsize=7.5)
ax[0].set_title(f'scene86 nnz exponent {nnz_exp:.2f} over N 1,270 -> 11,430 (dense: 2)', fontsize=9)
ax[1].plot(ns, [100 * rs[n]['density'] for n in ns], 'o-', label='scene86 refinements')
for n in ns:
    ax[1].annotate(f'{100 * rs[n]["density"]:.1f} %', (n, 100 * rs[n]['density']), textcoords='offset points', xytext=(6, 4), fontsize=8)
ax[1].plot([8051], [100 * rs_lr3['density']], '*', ms=13, color='C3', label='LR3')
ax[1].annotate(f'LR3 {100 * rs_lr3["density"]:.2f} %', (8051, 100 * rs_lr3['density']), textcoords='offset points', xytext=(6, 4), fontsize=8)
ax[1].set_xscale('log'); ax[1].set_xlabel('patches N'); ax[1].set_ylabel('Ft density [%]'); ax[1].set_ylim(0, 21); ax[1].legend(fontsize=8)
ax[1].set_title(f'LR3 row nnz median {rs_lr3["row_nnz_median"]:.0f} / p95 {rs_lr3["row_nnz_p95"]:.0f} / max {rs_lr3["row_nnz_max"]:.0f} (of 8,051 senders)', fontsize=9)
save(fig, 'wl117_06_relation_sparsity_measurements.png', 'WL117 actual relation sparsity (scene86 refinements and LR3)')
REP['relation_structure'] = {'scene86': rs, 'LR3': rs_lr3, 'scene86_nnz_exponent': nnz_exp}

# ------------------------------------------------------------------ 7. static vs dynamic lifecycle
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for i, spp in enumerate((1, 4)):
    v = [lr3['B3']['ops'][f'{o}_{spp}spp']['median_ms'] for o in ('static', 'source_update', 'full_recompute')]
    p95 = [lr3['B3']['ops'][f'{o}_{spp}spp']['p95_ms'] for o in ('static', 'source_update', 'full_recompute')]
    ax[0].bar(np.arange(3) + (i - 0.5) * 0.38, v, 0.36, yerr=[np.zeros(3), np.array(p95) - np.array(v)], capsize=3, label=f'B3 {spp} spp (bar: median, whisker: p95)')
    for xx, vv in zip(np.arange(3) + (i - 0.5) * 0.38, v):
        ax[0].text(xx, vv + 0.4, f'{vv:.2f}', ha='center', fontsize=8)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['static frame\n(cached table)', 'source update\n(cached factors)', 'full recompute\n(same geometry;\ncost diagnostic)'], fontsize=8)
objlines(ax[0]); ax[0].legend(fontsize=7, loc='upper left'); ax[0].set_ylabel('[ms]'); ax[0].set_title('F2 LR3 640 x 360 (no LR3 geometry edit exists)', fontsize=9)
ops86 = ['512x1', '512x4', '1024x1']
for j, (k, lab, col) in enumerate((('V_SSS_TOUR_B3_full', 'B3_full', C['B3_full']), ('V_SSS_TOUR_B3_sel', 'B3_sel', C['B3_sel']))):
    ax[1].bar(np.arange(3) + (j - 0.5) * 0.38, [S[k]['dynamic_frame_ms'][o]['median'] for o in ops86], 0.36, color=col, label=f'{lab} dynamic frame (geometry edit)')
ax[1].plot(np.arange(3), [S['V_SSS_TOUR_B3_full']['static_frame_ms'][o] for o in ops86], 'k_', ms=30, mew=2, label='static frame (cached table)')
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(ops86); objlines(ax[1]); ax[1].set_ylim(0, 23)
ax[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(0, 0.95)); ax[1].set_ylabel('[ms]')
ax[1].set_title('F1 scene86 V_SSS_TOUR (N = 1,270)', fontsize=9)
for j, arm in enumerate(arms3):
    r = REPN['arms'][arm]
    vals = [r['B3_frame_512_1spp']['median_ms'], r['B3_generator']['median_ms'] + r['B3_table_assembly']['median_ms'], r['B3_edit_to_table']['median_ms']]
    ax[2].bar(np.arange(3) + (j - 1) * 0.27, vals, 0.25, label=lbl3[arm])
ax[2].set_yscale('log'); ax[2].set_xticks(range(3))
ax[2].set_xticklabels(['static frame\n512^2 x 1', 'generator + table\n(cached geometry\nstate)', 'edit to table\n(eager tracer chain;\nclass D)'], fontsize=8)
objlines(ax[2]); ax[2].legend(fontsize=7, loc='upper left'); ax[2].set_ylabel('[ms] (log)'); ax[2].set_title('F3 representations (B3), cost115 sphere edit', fontsize=9)
save(fig, 'wl117_07_static_vs_dynamic_lifecycle_costs.png', 'WL117 lifecycle: static frame vs source update vs geometry update')

# ------------------------------------------------------------------ 8. full rebuild vs selective update
WLS = ['SEL', 'V_SSS_TOUR', 'V_NEAR_TOUR', 'V_SSS_ANIM']
fig, ax = plt.subplots(figsize=(14, 5))
xx = np.arange(len(WLS)); w = 0.2
for i, (suf, lab, col) in enumerate((('B_sel_r1', 'B_sel (WL101)', C['B_sel']), ('B_full', 'B_full (WL101)', C['B_full']), ('B3_sel', 'B3_sel', C['B3_sel']), ('B3_full', 'B3_full', C['B3_full']))):
    tot = [S[f'{wl}_{suf}']['dynamic_frame_ms']['512x1']['median'] for wl in WLS]
    rel = [S[f'{wl}_{suf}']['parts_median_ms']['relation_update'] for wl in WLS]
    ax.bar(xx + (i - 1.5) * w, rel, w, color=col, hatch='xx', edgecolor='white')
    ax.bar(xx + (i - 1.5) * w, np.array(tot) - np.array(rel), w, bottom=rel, color=col, label=lab)
    for a_, t_ in zip(xx + (i - 1.5) * w, tot):
        ax.text(a_, t_ + 0.15, f'{t_:.2f}', ha='center', fontsize=7)
for wl_i, wl in enumerate(WLS):
    for k, mk in (('B_sel_r1', 'x'), ('B_full_r1', '+')):
        ax.plot(wl_i + (-1.5 if k == 'B_sel_r1' else -0.5) * w, b0[f'{wl}_{k}']['512x1'], mk, color=C['B0'], ms=9, mew=2,
                label=('B0 3090 ' + k.split('_r1')[0]) if wl_i == 0 else None)
ax.set_xticks(xx); ax.set_xticklabels(WLS); ax.set_ylabel('dynamic frame 512^2 x 1 [ms] (hatched = relation update)'); objlines(ax); ax.legend(fontsize=7, ncol=3)
save(fig, 'wl117_08_full_rebuild_vs_selective_update_scene86.png', 'WL117 same-checkpoint full relation rebuild vs selective (dirty re-trace) update, scene86 F1 workloads')
REP['scene86'] = {k: {'dynamic_frame_ms': {o: v['dynamic_frame_ms'][o]['median'] for o in ops86}, 'p99_512x1': v['dynamic_frame_ms']['512x1'].get('p99'),
                      'parts': v['parts_median_ms'], 'static': v['static_frame_ms'], 'table_rel_l1_vs_model86_max': v['table_rel_l1_vs_model86_max'],
                      'revisit_equal': v['revisit_equal'], 'revisit_unequal': v['revisit_unequal'], 'memory': v['memory']} for k, v in S.items()}
REP['scene86_B0_3090'] = b0

# ------------------------------------------------------------------ 9. quality-preservation matrix
TOL = json.loads((EXP / 'protocol' / 'wl117.json').read_text())['correctness']['tolerances']
tests = {}
for tag, root in (('5080 local', L / 'dev'), ('3090 LabServer69 (dev)', R / 'dev69' / 'dev')):
    for ck in ('F10202', 'F10203', 'F10208'):
        p = root / f'test117_lr3_{ck}.json'
        if p.exists():
            tests[f'{ck} {tag}'] = json.loads(p.read_text())
ROWS = [('T1 geometry identity', 'T1_pass', lambda d: f'{max(d["T1_geometry"][k] for k in ("pc", "pn", "pt", "parea")):.1e}'),
        ('T2 relation rays vs WL114A npz (generated on the 5080)', 'T2_pass', lambda d: f'{d["T2_relation_mismatch_vs_npz"]:.1e}'),
        ('T3 source vs WL114C stored (3090) / vs eager', 'T3_pass', lambda d: f'{d["T3_source_rel_l1_vs_wl114c"]:.1e} / {d["T3_source_maxrel_vs_eager_numpy"]:.0e}'),
        ('T4 table B2 vs WL114C; B3 vs B2', 'T4_pass', lambda d: f'{d["T4_table_B2_vs_wl114c"]["rel_l1"]:.1e}; {d["T4_table_B3_vs_B2"]["rel_l1"]:.1e}'),
        ('T5 CUDA graph vs no graph', 'T5_pass', lambda d: f'{d["T5_graph_vs_nograph"]["rel_l1"]:.1e}'),
        ('T6 zero source / superposition / min', 'T6_pass', lambda d: f'{d["T6_zero_source_max_abs"]:.0e} / {d["T6_superposition_rel_l1"]:.0e} / {d["T6_min_value"]:.0e}'),
        ('T7 frame frozen vs eager; B3 vs B2', 'T7_pass', lambda d: f'{max(d["T7_frozen_vs_eager_component_mean_rel"]):.0e}; {max(d["T7_B3_vs_B2_component_mean_rel"]):.0e}'),
        ('T8 converged readout vs WL114C (3090)', 'T8_pass', lambda d: (f'{max(max(v["component_mean_rel"].values()) for v in d["T8_readout_vs_wl114c"].values() if "component_mean_rel" in v):.1e}'
                                                                      if any('component_mean_rel' in v for v in d.get('T8_readout_vs_wl114c', {}).values()) else 'n/a'))]
cols = list(tests)
extra_rows = []
for arm in arms3:
    ch = REPN['arms'][arm]['checks']
    extra_rows.append((f'F3 {lbl3[arm]}: B3 vs B1 table rel L1 / frozen = direct frame', ch['table_rel_l1_B3_vs_B1'] <= TOL['table_rel_l1'] and ch['frame_frozen_vs_direct_max_abs'] == 0.0,
                       f'{ch["table_rel_l1_B3_vs_B1"]:.1e} / {ch["frame_frozen_vs_direct_max_abs"]:.0e}'))
for arm in arms3:
    xs = P['rep']['cross_stack_frame_mean_rel'][arm]
    extra_rows.append((f'F3 {lbl3[arm]}: B3 frame (3.9.1) vs original-stack B1 frame (3.5.1), same seed', max(xs.values()) <= TOL['frame_mean_rel'], f'{max(xs.values()):.1e}'))
for wl in WLS:
    k = f'{wl}_B3_full'
    extra_rows.append((f'F1 {wl}: B3 table vs model86 / revisit digests', S[k]['table_rel_l1_vs_model86_max'] <= TOL['table_rel_l1'] and S[k]['revisit_unequal'] == 0,
                       f'{S[k]["table_rel_l1_vs_model86_max"]:.1e} / {S[k]["revisit_equal"]} eq, {S[k]["revisit_unequal"]} neq'))
extra_rows.append(('LR3 figure run: B3 vs B1 table / 4 spp frame (same seed)', FD['table_B3_vs_B1']['rel_l1'] <= TOL['table_rel_l1'],
                   f'{FD["table_B3_vs_B1"]["rel_l1"]:.1e} / e1 e2 bitwise, hl {FD["frame_B3_vs_B1_4spp"]["hl"]["max_abs"]:.0e}'))
fig, ax = plt.subplots(figsize=(17, 9)); ax.axis('off')
cell = [[r[0]] + [(r[2](tests[c]) if r[1] in tests[c] else 'n/a') for c in cols] for r in ROWS]
colors = [['#ffffff'] + [('#d8efd5' if tests[c].get(r[1]) else ('#f6d5cf' if r[1] in tests[c] and tests[c][r[1]] is False else '#eeeeee')) for c in cols] for r in ROWS]
t1 = ax.table(cellText=cell, cellColours=colors, colLabels=['LR3 test (frozen tolerance)'] + cols, loc='upper center', cellLoc='center',
              colWidths=[0.28] + [0.72 / len(cols)] * len(cols), bbox=[0, 0.45, 1, 0.55])
t1.auto_set_font_size(False); t1.set_fontsize(6.6)
t2 = ax.table(cellText=[[r[0], r[2], 'PASS' if r[1] else 'FAIL'] for r in extra_rows], cellColours=[['#ffffff', '#ffffff', '#d8efd5' if r[1] else '#f6d5cf'] for r in extra_rows],
              colLabels=['F1 / F3 / figure-run equivalence', 'value', 'status'], loc='lower center', colWidths=[0.6, 0.3, 0.1], bbox=[0, 0, 1, 0.42], cellLoc='left')
t2.auto_set_font_size(False); t2.set_fontsize(6.8)
save(fig, 'wl117_09_quality_preservation_matrix.png', 'WL117 numerical / rendering preservation (green = within frozen tolerance, red = outside; T2 / T3 / T8 failures are cross-GPU reference comparisons)')
REP['tests'] = {c: {k: v for k, v in tests[c].items() if k not in ('versions', 'tolerances')} for c in cols}
REP['equivalence_rows'] = [{'check': r[0], 'pass': bool(r[1]), 'value': r[2]} for r in extra_rows]


# ------------------------------------------------------------------ 10. / 11. renders and absolute error maps
def tm(x, s=1.0):
    return np.clip((np.asarray(x, np.float64) * s) ** (1 / 2.2), 0, 1)


Z = np.load(L / 'figdata' / 'lr3_frames_F10202.npz')
REF = np.load(R.parent / 'ecro_lr3_114c' / 'eval' / 'VDEN_F_10202_spp512_h0.npz')
img = lambda pre: Z[f'{pre}_e1'] + Z[f'{pre}_e2'] + Z[f'{pre}_hl']
lr_b1, lr_b3, lr_b3c = img('B1_4spp'), img('B3_4spp'), img('B3_512_h0')
lr_ref = REF['e1'] + REF['e2'] + REF['hl']


def f3(stack, arm):
    z = np.load(L / 'prim' / f'rep_frame_{stack}_{arm}.npz')
    rgb = np.stack([z[f'e1{c}'] + z[f'e2{c}'] + z[f'x_{c}'] for c in range(3)], -1).astype(np.float64)
    return rgb.reshape(512, 512, 3)


F3I = {arm: (f3('orig', arm), f3('new', arm)) for arm in arms3}
fig, ax = plt.subplots(2, 4, figsize=(20, 7.2), gridspec_kw={'height_ratios': [0.56, 1.0], 'hspace': 0.12, 'wspace': 0.04})
for a_, (im, t_) in zip(ax[0], ((lr_b1, 'LR3 B1 reference path, 4 spp, seed 4000'), (lr_b3, 'LR3 B3 optimised, 4 spp, seed 4000'),
                               (lr_b3c, 'LR3 B3 converged 512 spp (5080)'), (lr_ref, 'WL114C stored readout 512 spp (3090)'))):
    a_.imshow(tm(im)); a_.set_title(t_, fontsize=9); a_.axis('off')
for a_, arm in zip(ax[1][:3], arms3):
    o, n = F3I[arm]
    a_.imshow(np.concatenate([tm(o), tm(n)], 1)); a_.set_title(f'F3 {lbl3[arm]}:\noriginal stack B1 (left) | WL117 B3 (right), 1 spp, same seed', fontsize=8.5); a_.axis('off')
ax[1][3].axis('off')
ax[1][3].text(0.02, 0.5, 'Display: gamma 1/2.2 of linear radiance,\nno exposure change.\nLR3 640 x 360; F3 512 x 512.\nEach pair: same checkpoint, same seed,\nsame frame program; the pair differs only\nin execution (and, for F3, the Mitsuba /\nDr.Jit stack: 3.5.1 vs 3.9.1).', fontsize=9.5, va='center')
save(fig, 'wl117_10_matched_renders_LR3_and_F3_before_after.png', 'WL117 matched renders (same checkpoint, same seed; the optimisation must not change the image)')

maps = {'LR3 |B3 - B1| 4 spp (same seed)': np.abs(lr_b3 - lr_b1).max(-1),
        'LR3 |B3 local 512 - WL114C 512 (3090)|\n(cross-GPU reference comparison)': np.abs(lr_b3c - lr_ref).max(-1)}
for arm in arms3:
    o, n = F3I[arm]
    maps[f'F3 {lbl3[arm]} |B3 (3.9.1) - B1 (3.5.1)|'] = np.abs(n - o).max(-1)
vmax = max(float(v.max()) for v in maps.values())
from matplotlib.colors import LogNorm  # noqa: E402
fig, ax = plt.subplots(2, 5, figsize=(22, 8.4), gridspec_kw={'hspace': 0.3})
for a_, b_, (t_, v) in zip(ax[0], ax[1], maps.items()):
    im = a_.imshow(v, cmap='magma', vmin=0, vmax=vmax); a_.set_title(f'{t_}\nmax {v.max():.2e}, mean {v.mean():.2e}', fontsize=8); a_.axis('off')
    im2 = b_.imshow(np.maximum(v, 1e-9), cmap='magma', norm=LogNorm(vmin=1e-9, vmax=vmax)); b_.set_title(f'same map, shared log scale\n{100 * float((v > 1e-6).mean()):.4f} % of pixels > 1e-6', fontsize=8); b_.axis('off')
fig.colorbar(im, ax=ax[0], fraction=0.012, label=f'linear, shared 0 .. {vmax:.3g}')
fig.colorbar(im2, ax=ax[1], fraction=0.012, label=f'log, shared 1e-9 .. {vmax:.3g}')
save(fig, 'wl117_11_absolute_error_maps_shared_scale.png', 'WL117 absolute error maps, ONE shared scale (row 1 linear, row 2 log of the same maps)')
REP['error_maps'] = {k.replace('\n', ' '): {'max': float(v.max()), 'mean': float(v.mean())} for k, v in maps.items()} | {'shared_vmax': vmax}

# ------------------------------------------------------------------ 12. failures and rejected optimisations
FAIL = [('Exact sparse Ft (CSR) as default', f'LR3 full {m("B3_sparse"):.2f} vs dense {m("B3_nograph"):.2f} ms: CSR build cost > SpMM saving at density 1.4 %', 'rejected (kept as B4 ablation)'),
        ('CUDA graph on LR3', f'{m("B3"):.2f} vs {m("B3_nograph"):.2f} ms (no gain); kept for small-N scene86 ({s86("V_SSS_TOUR_B3_full_nograph"):.2f} -> {s86("V_SSS_TOUR_B3_full"):.2f})', 'neutral at LR3'),
        ('Row chunking', f'{m("B3_chunk"):.2f} vs {m("B3_nograph"):.2f} ms: time-neutral, lower peak', 'memory option only'),
        ('WL115 sphere-edit freeze', 'sphere centre is a baked Python constant in the tracer chain: frozen replay would reuse the old geometry', 'not frozen (eager; class D)'),
        ('torch 2.8 static CUDA launcher (Windows)', 'OverflowError: 64-bit value passed as 32-bit C long; first local t_lr3 failed', 'execution fix: Triton launcher (Amendment 1)'),
        ('os._exit with Dr.Jit 1.5 (Windows)', 'fail-fast 0xC0000409 after all outputs (6 dev steps logged FAILED although complete)', 'execution fix: TerminateProcess wrapper'),
        ('T2 relation (LabServer69 dev)', 'WL114A rays were generated on the 5080: 0.029 % mismatch on the 3090, 0.0 on the 5080', 'cross-GPU reference; tolerance kept'),
        ('T3 / T8 (local)', 'source rel L1 1.7e-4 and readout e1 1.4e-3 vs WL114C stored data generated on the 3090 (same-machine B1 = B3 exact)', 'cross-GPU reference; tolerance kept'),
        ('Post-block contention check', f'max util {CA["contention_immediately_after_full_recompute_block"]["max_util"]:.0f} % = own trailing sample (0 % after 0.3 s; no foreign process in any check)', 'check artefact (post hoc, see figdata)'),
        ('Source encoding process-level nondeterminism', 'rel L1 1e-7 .. 1e-6 between processes on both stacks (one 1.7e-4 outlier on 69)', 'unresolved, below table tolerance'),
        ('LR3 cold start', f'host patch tables {lr3["B3"]["init"]["init_patch_tables_host_ms"] / 1e3:.1f} s of {lr3["B3"]["init"]["init_total_ms"] / 1e3:.1f} s init', 'not optimised (class D)')]
table_fig([list(f) for f in FAIL], ['item', 'evidence', 'disposition'], [0.22, 0.56, 0.22], [44, 118, 44], 'WL117 failure and rejected-optimisation record',
          'wl117_12_failures_and_rejected_optimisations.png')
REP['failures'] = [dict(zip(('item', 'evidence', 'disposition'), f)) for f in FAIL]

# ------------------------------------------------------------------ objectives / summary
objt = {}
for op in OPS:
    v = lr3['B3']['ops'][op]
    objt[f'LR3 {op}'] = {'median_ms': v['median_ms'], 'p95_ms': v['p95_ms'], **{k: v['median_ms'] <= t for k, t in zip(('10ms', '15ms', '20ms'), OBJ)}}
for wl in WLS:
    for arm in ('B3_full', 'B3_sel'):
        for o in ops86:
            v = S[f'{wl}_{arm}']['dynamic_frame_ms'][o]['median']
            objt[f'scene86 {wl} {arm} {o}'] = {'median_ms': v, **{k: v <= t for k, t in zip(('10ms', '15ms', '20ms'), OBJ)}}
for arm in arms3:
    v = REPN['arms'][arm]['B3_edit_to_table']['median_ms']
    objt[f'F3 {arm} edit_to_table'] = {'median_ms': v, **{k: v <= t for k, t in zip(('10ms', '15ms', '20ms'), OBJ)}}
REP['objectives'] = objt
REP['contention'] = {'primary_checks_foreign_processes': 'none in any before / after check', 'artefact_test': CA, 'burst_test': {k: FD[k] for k in ('contention_immediately_after_burst', 'contention_3s_after', 'util_trace_after_burst')}}
REP['figdata'] = {k: FD[k] for k in ('table_B3_vs_B1', 'frame_B3_vs_B1_4spp', 'readout_B3_local_vs_WL114C_server', 'readout_512_s')}
REP['F3'] = {arm: {k: (v['median_ms'] if isinstance(v, dict) and 'median_ms' in v else v) for k, v in REPN['arms'][arm].items() if k not in ('profile_original', 'profile_gen117', 'checks')} for arm in arms3}
REP['F3_orig_stack'] = {arm: {k: (v['median_ms'] if isinstance(v, dict) and 'median_ms' in v else v) for k, v in REPO_['arms'][arm].items()} for arm in arms3}
(OUT / 'report117.json').write_text(json.dumps(REP, indent=1, default=float))
(OUT / 'figures.json').write_text(json.dumps({'figures': FIG}, indent=1))
print('\n'.join(FIG))
