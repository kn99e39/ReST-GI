"""WL118 reviewer figures -> OUT (evaluation/118). Readable names; residual maps on ONE absolute scale over every residual map of WL118
(sqrt colour map, real-unit colour bar). Plots read the result JSONs; the render panels (--renders) run on the GPU (development
workload only: scene86 V_SSS_ANIM and SSS-room SEQ_A_lift are development data; no held-out data is rendered for a candidate).

  python figures118.py RESULTS_DIR OUT [--renders=1]
"""
import glob, json, math, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RENDERS = '--renders=1' in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
made, skipped = [], []
TAUS = ('1e-05', '0.0001', '0.0003', '0.001', '0.003', '0.01', '0.03', '0.1')
WCOL = {'s86_SEL': '#3c3c3c', 's86_V_SSS_ANIM': '#2a78d6', 's86_V_SSS_ANIM_scale3': '#6250d6', 'sss_SEQ_A_lift': '#e34948',
        'sss_SEQ_B_slide': '#eda100', 'sss_SEQ_C_independent': '#1baf7a'}
ARMC = {'F': '#3c3c3c', 'E1': '#2a78d6', 'E2': '#1baf7a', 'S': '#e34948', 'A': '#eda100'}


def save(fig, name, caption):
    fig.savefig(OUT / name, dpi=120, bbox_inches='tight'); plt.close(fig)
    made.append({'file': name, 'caption': caption})


def rd(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def wcol(k):
    for p, c in WCOL.items():
        if k.startswith(p) and (p != 's86_V_SSS_ANIM' or 'scale3' not in k):
            return c
    return '#888'


# ------------------------------------------------------------------------------------------------ Stage A: dependency
def fig_dependency():
    files = sorted(glob.glob(str(RES / 'stageA' / 'dep' / '*.json')))
    if not files:
        skipped.append('dependency'); return
    D = {Path(f).stem: json.load(open(f)) for f in files}
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.6))
    for i, (k, d) in enumerate(D.items()):
        ev = d['events']
        fr = [(e['counts'].get('moved', 0) + e['counts'].get('rel_only', 0)) / e['counts']['all'] for e in ev]
        axs[0].scatter(np.full(len(fr), i) + np.random.RandomState(i).uniform(-0.15, 0.15, len(fr)), fr, s=10, color=wcol(k))
        for l in range(3):
            g = [e['gm_rel_change'][l] for e in ev]
            axs[1].scatter(np.full(len(g), i) + (l - 1) * 0.22, g, s=8, color=wcol(k), marker='os^'[l])
        tf = [e['token_rel_change'][3]['all']['median'] for e in ev]
        axs[2].scatter(np.full(len(tf), i), tf, s=10, color=wcol(k))
    for ax in axs:
        ax.set_xticks(range(len(D))); ax.set_xticklabels(list(D), rotation=70, ha='right', fontsize=7)
    axs[0].set_ylabel('fraction of patches'); axs[0].set_title('moved + relation-changed patches per edit (structural seed)', fontsize=9)
    axs[1].set_yscale('log'); axs[1].set_ylabel('|gm_new - gm_old| / |gm_old|'); axs[1].set_title('global-mean change per edit (rounds 0 / 1 / 2: o / s / ^)', fontsize=9)
    axs[2].set_yscale('log'); axs[2].set_ylabel('median relative token change'); axs[2].set_title('final-token change per edit (median over all patches)', fontsize=9)
    save(fig, 'stageA_structural_seed_fraction_global_mean_change_and_token_change_per_edit_by_development_workload_dots.png',
         'Stage A, development workloads (every edit, no reset): fraction of patches that moved or whose relation row (hit / dbin) changed; relative change '
         'of the per-round global mean gm that every token receives; median relative change of the final token. N = 1,270 except scale3 (N = 11,430).')
    fig, ax = plt.subplots(figsize=(14, 4.6))
    cls = ('moved', 'rel_only', 'hop1', 'far')
    pos, data, lab, col = [], [], [], []
    x = 0
    for k, d in D.items():
        for j, c in enumerate(cls):
            v = [e['token_rel_change'][3][c]['median'] for e in d['events'] if c in e['token_rel_change'][3]]
            if v:
                data.append(v); pos.append(x + j * 0.2); lab.append(''); col.append(['#e34948', '#eda100', '#2a78d6', '#1baf7a'][j])
        x += 1
    b = ax.boxplot(data, positions=pos, widths=0.16, patch_artist=True, showfliers=False)
    for p_, c_ in zip(b['boxes'], col):
        p_.set_facecolor(c_)
    ax.set_xticks(range(len(D))); ax.set_xticklabels(list(D), rotation=60, ha='right', fontsize=7); ax.set_yscale('log')
    for j, c in enumerate(cls):
        ax.plot([], [], color=['#e34948', '#eda100', '#2a78d6', '#1baf7a'][j], lw=6, label=c)
    ax.legend(fontsize=7); ax.set_ylabel('per-edit median relative final-token change')
    ax.set_title('Final-token change by patch class (moved / relation row changed / 1 relation hop / farther)', fontsize=9)
    save(fig, 'stageA_final_token_change_by_patch_class_moved_relation_changed_hop1_far_box.png',
         'Distribution over edits of the per-class median relative change of the final token. Classes: patches of the moved object, stationary patches '
         'whose relation row changed, patches one relation hop away, farther patches. The far class is empty when the structural seed covers almost every patch.')
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    for k, d in D.items():
        ev = d['events']
        read = 'B_sub' if 'B_sub' in ev[0]['counterfactual']['hop0']['err'] else 'B'
        xs, ys = [], []
        for t in TAUS:
            fr = np.median([e['counterfactual'][f'tauonly{t}']['frac']['c'] for e in ev])
            rr = np.median([e['counterfactual'][f'tauonly{t}']['err'][read]['rel_l1'] / max(e['counterfactual']['stale']['err'][read]['rel_l1'], 1e-30)
                            for e in ev if 'stale' in e['counterfactual']]) if 'stale' in ev[-1]['counterfactual'] else np.nan
            ab = np.median([e['counterfactual'][f'tauonly{t}']['err'][read]['rel_l1'] for e in ev])
            xs.append(fr); ys.append((rr, ab))
        axs[0].plot(xs, [y[0] for y in ys], marker='o', color=wcol(k), label=k)
        axs[1].plot(xs, [y[1] for y in ys], marker='o', color=wcol(k), label=k)
    axs[0].axhline(0.05, color='#b00', ls='--', lw=0.9); axs[0].text(0.02, 0.055, 'frozen budget 5 % of the edit response', color='#b00', fontsize=7)
    axs[1].axhline(1e-3, color='#b00', ls='--', lw=0.9)
    for ax in axs:
        ax.set_xlabel('fraction of head rows re-evaluated (median over edits)'); ax.set_yscale('log'); ax.legend(fontsize=6)
    axs[0].set_ylabel('table error / per-edit stale error'); axs[1].set_ylabel('table rel L1 vs full recompute')
    fig.suptitle('Stage A counterfactual: heads re-evaluated only where the final token moved by more than tau (tau 1e-5 ... 1e-1, right to left)', fontsize=9)
    save(fig, 'stageA_counterfactual_token_gated_head_reuse_recomputed_fraction_vs_table_error_relative_and_absolute_lines.png',
         'Per-edit diagnostic (not a runtime arm): exact tokens, heads re-evaluated only on patches whose final token changed by more than tau, the other '
         'rows taken from the previous state; error of the read table vs the fresh full recompute, relative to the error of reusing ALL previous factors '
         '(left; the frozen Stage C budget is 5 %) and absolute (right).')


def fig_selection():
    sel = rd(RES / 'stageC_dev' / 'selection.json')
    if not sel:
        skipped.append('selection'); return
    taus = list(sel['by_tau'])
    wls = list(sel['by_tau'][taus[0]]['workloads'])
    M = np.array([[sel['by_tau'][t]['workloads'][w]['worst']['rel_ratio'] for t in taus] for w in wls])
    F_ = np.array([[sel['by_tau'][t]['workloads'][w]['recomputed_frac_median'] for t in taus] for w in wls])
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    im = axs[0].imshow(np.log10(np.maximum(M, 1e-4)), cmap='RdYlGn_r', vmin=-3, vmax=0, aspect='auto')
    for i in range(len(wls)):
        for j in range(len(taus)):
            nb = sel['by_tau'][taus[j]]['workloads'][wls[i]]['n_breaches']
            axs[0].text(j, i, f"{M[i, j]:.3f}\n{nb} br." if nb else f"{M[i, j]:.3f}", ha='center', va='center', fontsize=6)
            axs[1].text(j, i, f"{F_[i, j]:.2f}", ha='center', va='center', fontsize=7)
    axs[1].imshow(F_, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for ax in axs:
        ax.set_xticks(range(len(taus))); ax.set_xticklabels(taus); ax.set_yticks(range(len(wls))); ax.set_yticklabels(wls, fontsize=7); ax.set_xlabel('tau')
    axs[0].set_title('worst (table error / per-edit stale error); budget 0.05; br. = breaching edits', fontsize=9)
    axs[1].set_title('median fraction of head rows re-evaluated', fontsize=9)
    fig.colorbar(im, ax=axs[0], label='log10 worst ratio')
    fig.suptitle(f"Stage C frozen tau selection on the development workloads: tau* = {sel['tau_star']} (arm A not admitted)", fontsize=10)
    save(fig, 'stageC_development_tau_grid_worst_error_ratio_and_recomputed_fraction_by_workload_table.png',
         'Arm A (token-gated head reuse with t_ref and full-refresh path) on every development workload and tau of the frozen grid: worst ratio of the '
         'table error to the per-edit stale error over all edits (the frozen budget allows 0.05 together with 1e-3 absolute and 5e-4 frame error) and the '
         'median re-evaluated fraction. No tau meets the budget everywhere.')


# ------------------------------------------------------------------------------------------------ costs
def fig_costs():
    T = {}
    for f in sorted(glob.glob(str(RES / 'stageA' / 'timing' / 'F_s86_*.json'))):
        d = json.load(open(f)); T[Path(f).stem] = d
    if not T:
        skipped.append('costs'); return
    order = sorted(T, key=lambda k: (T[k]['N'], k))
    parts = ('geometry_update', 'relation_update', 'lights', 'source', 'generator_apply', 'table_handoff', 'frame')
    pc = ['#4e79a7', '#f28e2b', '#bab0ac', '#59a14f', '#e15759', '#76b7b2', '#b07aa1']
    fig, axs = plt.subplots(1, 2, figsize=(17, 5))
    bottom = np.zeros(len(order))
    for p, c in zip(parts, pc):
        v = np.array([T[k]['summary']['parts_ms'][p]['median'] for k in order])
        axs[0].bar(range(len(order)), v, bottom=bottom, color=c, label=p, edgecolor='white', linewidth=0.5); bottom += v
    axs[0].set_xticks(range(len(order))); axs[0].set_xticklabels([f"{k.replace('F_s86_', '')}\nN={T[k]['N']}" for k in order], fontsize=7)
    for y in (10, 15, 20):
        axs[0].axhline(y, color='#999', ls=':', lw=0.8)
    axs[0].set_ylabel('ms (median over timed edits)'); axs[0].legend(fontsize=7)
    axs[0].set_title('F (WL117 optimised full recompute) dynamic frame, 512^2 x 1 spp, RTX 3090; dotted 10 / 15 / 20 ms', fontsize=9)
    C = {}
    for f in sorted(glob.glob(str(RES / 'stageA' / 'cost' / 'cost_*.json'))):
        d = json.load(open(f)); C[Path(f).stem] = d
    keys = sorted([k for k in C if 'substages_compiled' in C[k]], key=lambda k: C[k]['N'])
    groups = {'form factors + gather': lambda s: s['form_factors_and_gather_cache'], 'tokens + message passing': lambda s: s['token_construction'] + sum(v for kk, v in s.items() if kk.startswith(('message', 'global_agg', 'token_update'))),
              'heads c / a': lambda s: s['directional_heads_c_a'], 'heads Q / P': lambda s: s['global_heads_Q_P'],
              'apply + table': lambda s: sum(v for kk, v in s.items() if kk.startswith(('apply', 'high_table')))}
    bottom = np.zeros(len(keys))
    for (g, fn), c in zip(groups.items(), ['#f28e2b', '#59a14f', '#e15759', '#ff9da7', '#b07aa1']):
        v = np.array([fn(C[k]['substages_compiled']) for k in keys])
        axs[1].bar(range(len(keys)), v, bottom=bottom, color=c, label=g, edgecolor='white', linewidth=0.5); bottom += v
    axs[1].set_xticks(range(len(keys))); axs[1].set_xticklabels([f"{k.replace('cost_', '')}\nN={C[k]['N']}" for k in keys], fontsize=7)
    axs[1].set_ylabel('ms (CUDA events, instrumented)'); axs[1].legend(fontsize=7)
    axs[1].set_title('Generator + apply substages with compiled head rows (gen117), RTX 3090', fontsize=9)
    save(fig, 'stageA_F_dynamic_frame_breakdown_and_generator_substages_by_patch_count_RTX3090_stacked_bar.png',
         'Left: WL117 B3 full recompute on the scene86 workloads re-measured on the LabServer69 RTX 3090 (torch 2.3.1, Mitsuba 3.8.0): per-part medians '
         'of the dynamic frame (geometry update, relation re-trace, light, source, generator + apply, hand-off, 1-spp frame). Right: compiled generator '
         'substages (instrumented), scene86 scales and LR3 (same geometry; no LR3 edit exists).')
    sel = rd(RES / 'stageC_dev' / 'selection.json')
    if sel and sel.get('bucket'):
        fig, ax = plt.subplots(figsize=(10, 4.6))
        for N, b in sorted(sel['bucket'].items(), key=lambda x: int(x[0])):
            xs = [int(k) / int(N) for k in b['buckets_ms']] + [1.0]
            ys = list(b['buckets_ms'].values()) + [b['full_ms']]
            ax.plot(xs, ys, marker='o', label=f'N = {N}: row-subset heads (bucket graph)')
            ax.axhline(b['full_ms'], ls=':', lw=0.7, color=ax.lines[-1].get_color())
        ax.set_xlabel('fraction of head rows evaluated (bucket size / N)'); ax.set_ylabel('ms per graph replay (median)'); ax.set_yscale('log')
        ax.set_title('Cost of evaluating the heads on a subset of patch rows (incl. gather / scatter), CUDA-graph replay, RTX 3090 (dotted: all rows)', fontsize=9)
        ax.legend(fontsize=7)
        save(fig, 'stageC_row_subset_head_evaluation_cost_vs_fraction_of_rows_by_patch_count_graph_replay_lines.png',
             'Graph-captured row-subset head programs of arm A on development V_SSS_ANIM at four scales (one static bucket shape each, rows padded by '
             'repeating an index) vs the all-row head program. This is the most arm A could save per edit before its token pass, decision sync and apply.')


# ------------------------------------------------------------------------------------------------ Stage D
def fig_stageD():
    files = sorted(glob.glob(str(RES / 'stageD' / 'rt' / '*.json')))
    if not files:
        skipped.append('stageD'); return
    R_ = {Path(f).stem: json.load(open(f)) for f in files}
    for wl in ('V_SSS_TOUR', 'V_NEAR_TOUR'):
        fig, ax = plt.subplots(figsize=(13, 4.4))
        for a in ('F', 'E1', 'E2', 'S'):
            d = R_.get(f'rt_{wl}_{a}')
            if not d:
                continue
            ev = [e for e in d['events'] if not e['warm']]
            ax.plot([e['i'] for e in ev], [sum(e['parts_ms'].values()) for e in ev], marker='.', color=ARMC[a],
                    label=f"{a}: median {d['summary']['dynamic_frame_ms']['median']:.2f} ms")
        ax.set_xlabel('event (timed edits; 3 tours of 8 configurations)'); ax.set_ylabel('dynamic frame ms (sum of parts)')
        ax.set_title(f'Stage D {wl} (independent): per-edit dynamic frame latency by arm, 512^2 x 1 spp, RTX 3090', fontsize=9); ax.legend(fontsize=7)
        save(fig, f'stageD_{wl}_per_edit_dynamic_frame_latency_by_arm_F_E1_E2_S_lines.png',
             f'Every timed edit of {wl} for F (WL117 full recompute), E1 (exact invariant-input cache), E2 (E1 + exact geometry-state memo, LRU 8; hits only on '
             'exact revisits of a configuration) and S (diagnostic: no generator, previous factors). Same machine, same relation re-trace.')
    rows = []
    for k, d in R_.items():
        rows.append((d['workload'], d['scale'], d['arm'], d['N'], d['summary']['dynamic_frame_ms']['median'], d['summary']['dynamic_frame_ms']['p90'],
                     d['summary']['parts_ms']['generator_apply']['median']))
    Ns = sorted({(r[0], r[1], r[3]) for r in rows}, key=lambda x: (x[0], x[2]))
    fig, ax = plt.subplots(figsize=(14, 4.8))
    w = 0.2
    for j, a in enumerate(('F', 'E1', 'E2', 'S')):
        v = [next((r[4] for r in rows if (r[0], r[1], r[3]) == n and r[2] == a), np.nan) for n in Ns]
        ax.bar(np.arange(len(Ns)) + (j - 1.5) * w, v, width=w, color=ARMC[a], label=a)
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels([f'{n[0]}\nscale {n[1]:g}, N={n[2]}' for n in Ns], fontsize=7)
    for y in (10, 15, 20):
        ax.axhline(y, color='#999', ls=':', lw=0.8)
    ax.set_ylabel('median dynamic frame ms'); ax.legend(fontsize=7)
    ax.set_title('Stage D median dynamic frame latency by arm and workload (RTX 3090); dotted 10 / 15 / 20 ms objectives', fontsize=9)
    save(fig, 'stageD_median_dynamic_frame_latency_by_arm_and_workload_RTX3090_bar.png',
         'Median end-to-end edit-to-frame latency (sum of the timed parts) per arm on the independent workloads; S is a diagnostic lower bound (no generator), '
         'not a deployable arm.')


# ------------------------------------------------------------------------------------------------ renders (development data only)
def fig_renders():
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_rt117')); sys.path.insert(0, str(HERE.parent / 'ecro_dyn101'))
    os.environ['FREEZE'] = '1'
    import seq101 as Q  # noqa: E402
    import rt117_sss as RS  # noqa: E402
    import common118 as CM  # noqa: E402
    R = RS.R; torch = R.torch
    case, start, ev = Q.workload('V_SSS_ANIM')
    model = R.load_model(case)
    rt = RS.RT117(start[0], case, model, start[1], graph=False, gen_opts={'compile': False})
    gen = rt._gen
    cam = dict(R.C100.P['datasets'][case]['camera'], res=512)

    def pack(gs, s):
        rec = CM.capture(gen, gs); f = CM.heads(gen, rec['t'][-1], gs)
        return rec, f, CM.outputs(gen, f, gs, s, rec['c'])
    k = 8                                          # one development edit of the animation (a7 -> a8)
    for g, L, sid in ev[:k]:
        rt.set_geom(g); rt.rebuild_state(); rt.set_light(L)
    rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
    gs0 = type('G', (), {})()
    for a in ('N', 'cen', 'nrm', 'tan', 'area', 'mat', 'hit', 'dbin'):
        v = getattr(rt.gs, a); setattr(gs0, a, v.clone() if torch.is_tensor(v) else v)
    r0, f0, o0 = pack(rt.gs, rt.source())
    g, L, sid = ev[k]
    rt.set_geom(g); rt.rebuild_state(); rt.set_light(L)
    rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
    s = rt.source()
    r1, f1, o1 = pack(rt.gs, s)
    tfin = CM.per_row_rel_l2(r1['t'][-1], r0['t'][-1])
    tables = {'full recompute F': o1[0], 'previous factors S': CM.outputs(gen, f0, rt.gs, s, r1['c'])[0]}
    for t in (0.003, 0.01):
        fm, fr = CM.mix_factors(f1, f0, tfin > t, rt.gs, gs0)
        tables[f'heads reused below tau {t:g} ({fr["c"]:.0%} re-evaluated)'] = CM.outputs(gen, fm, rt.gs, s, r1['c'])[0]
    imgs = {}
    for n, B in tables.items():
        acc = R.render_hq(rt, R.t2d(B.contiguous().view(-1)), cam, 512, 256, 11800 + k, b=32)
        imgs[n] = (acc[0:3] + acc[3:6] + acc[6:9]).T.reshape(512, 512, 3) / 256.0
    ref = imgs['full recompute F']
    lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722])
    resid = {n: np.abs(lum(im) - lum(ref)) for n, im in imgs.items() if n != 'full recompute F'}
    scale = max(float(r.max()) for r in resid.values())
    tone = lambda x: np.clip((x / (1 + x)) ** (1 / 2.2), 0, 1)
    n = len(imgs)
    fig, axs = plt.subplots(2, n, figsize=(3.4 * n, 7))
    for i, (nm, im) in enumerate(imgs.items()):
        axs[0, i].imshow(tone(im)); axs[0, i].set_title(nm, fontsize=8)
        if nm in resid:
            h = axs[1, i].imshow(np.sqrt(resid[nm]), cmap='magma', vmin=0, vmax=math.sqrt(scale)); axs[1, i].set_title(f'|{nm.split(" (")[0]} - F| luminance', fontsize=7)
        else:
            axs[1, i].axis('off')
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(h, ax=axs[1, :].tolist(), shrink=0.8)
    tv = np.linspace(0, math.sqrt(scale), 5); cb.set_ticks(tv); cb.set_ticklabels([f'{x * x:.3g}' for x in tv])
    cb.set_label('|HDR luminance error| (one WL118 scale, sqrt)', fontsize=7)
    fig.suptitle(f'scene86 V_SSS_ANIM (development) edit a{k - 1 if k else 0} -> {sid}: frames from different factor states, 512^2 x 256 spp, same seeds (max {scale:.3g})', fontsize=9)
    save(fig, 'stageA_scene86_animation_edit_frames_full_recompute_previous_factors_and_token_gated_head_reuse_with_absolute_residual_maps.png',
         'One development edit of the scene86 animation: the frame from the fresh full recompute F, from the previous state\'s factors (S, diagnostic), and '
         'from the Stage A counterfactual head reuse at two thresholds, all with the current relation and source and identical seeds (LOW identical), '
         f'with absolute luminance residuals vs F on one scale shared by every residual map of WL118 (max {scale:.3g}).')
    cen = rt.gs.cen.cpu().numpy(); tv_ = tfin.cpu().numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(cen[:, 0], cen[:, 1], c=np.log10(np.maximum(tv_, 1e-7)), s=6, cmap='viridis')
    ax.set_aspect('equal'); ax.set_xlabel('patch centre x (m)'); ax.set_ylabel('patch centre y (m)')
    fig.colorbar(sc, label='log10 relative final-token change')
    ax.set_title(f'Final-token change per patch for the edit -> {sid} (top view, all surfaces)', fontsize=9)
    save(fig, 'stageA_scene86_animation_edit_final_token_change_per_patch_top_view_map.png',
         'Top view of every patch centre coloured by the relative change of its final token for the same development edit: the change is not confined to '
         'the moved boxes; the global mean and the dense relation spread it over the room.')
    return scale


def main():
    extra = {}
    for f in (fig_dependency, fig_selection, fig_costs, fig_stageD):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            import traceback
            skipped.append(f'{f.__name__}: {e!r} {traceback.format_exc()[-300:]}')
    if RENDERS:
        try:
            extra['residual_scale_max_abs_luminance'] = fig_renders()
        except Exception as e:  # noqa: BLE001
            import traceback
            skipped.append(f'renders: {e!r} {traceback.format_exc()[-400:]}')
    (OUT / 'figures_manifest.json').write_text(json.dumps(dict({'figures': made, 'skipped': skipped}, **extra), indent=1))
    print('figures', len(made), 'skipped', skipped, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
