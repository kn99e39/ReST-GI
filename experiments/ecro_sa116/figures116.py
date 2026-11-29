"""WL116 reviewer figures -> evaluation/116/ (readable file names and titles; absolute residual maps on ONE shared absolute scale over every
residual image of this worklog, sqrt colour map with a real-unit colour bar; reference and prediction images shown alongside).
Reads results only; figures whose inputs are missing are skipped and listed in figures_manifest.json.

  python figures116.py ROOT OUT
"""
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402

LUMW = np.array([0.2126, 0.7152, 0.0722])
made, skipped = [], []
COL = {'PC4': '#3c3c3c', 'PC4_O': '#3c3c3c', 'CAR': '#eda100', 'CAR_O': '#eda100', 'CAR1': '#eda100', 'CAR2': '#c98a00',
       'J4_1': '#9a9a9a', 'J4_4': '#7fb0e0', 'J4_8': '#2a78d6', 'J16_1': '#e8a9c4', 'J16_4': '#b35a8c', 'J16_8': '#6250d6',
       'CARA4': '#1baf7a', 'CARA8': '#0f7a52', 'FINE_O': '#0f7a52', 'J16_8_O': '#6250d6', 'CMP_O': '#e34948', 'Q16_1': '#8a8a8a', 'Q16_4': '#555555',
       'B1': '#7a7a7a', 'B2': '#5a5a5a', 'CAM1': '#e34948', 'CAM2': '#b02a2a'}


def rd(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, out, name, caption):
    fig.savefig(out / name, dpi=120, bbox_inches='tight'); plt.close(fig)
    made.append({'file': name, 'caption': caption})


def lum(x):
    return x @ LUMW


def bar_summary(out, S, arms, name, title, caption):
    arms = [a for a in arms if S.get(a)]
    if not arms:
        skipped.append(name); return
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    vals = [('views passing the full 3 % gate', [S[a]['all_pass'] for a in arms], f"of {S[arms[0]]['n']} contact-valid views"),
            ('R1L failing 5 x 5 windows (total)', [S[a]['R1L_failing_total'] for a in arms], 'windows'),
            ('mean near-floor bias (%)', [100 * S[a]['near_bias_mean'] for a in arms], '%'),
            ('innermost ring (0-10 cm) mean |bias| (%)', [100 * (S[a]['ring0_abs_mean'] or 0) for a in arms], '%')]
    for ax, (t, v, u) in zip(axs, vals):
        ax.bar(range(len(arms)), v, color=[COL.get(a, '#888') for a in arms])
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=60, ha='right', fontsize=8)
        ax.set_title(t, fontsize=9); ax.set_ylabel(u, fontsize=8)
        if '%' in u and 'bias' in t and 'mean near' in t:
            ax.axhline(3, color='#b00', lw=0.8, ls='--'); ax.axhline(-3, color='#b00', lw=0.8, ls='--')
    fig.suptitle(title, fontsize=10)
    save(fig, out, name, caption)


# ------------------------------------------------------------------------------------------------------------ Stage A
def fig_stageA(root, out):
    dec = rd(root / 'analysis' / 'stageA_decision.json')
    if dec is None:
        skipped.append('stageA (decision missing)'); return
    arms = ('PC4', 'CAR', 'J4_1', 'J4_4', 'J4_8', 'J16_1', 'J16_4', 'J16_8', 'CARA4', 'CARA8')
    bar_summary(out, dec['summary'], arms, 'stageA_selection_views_gate_summary_by_physical_oracle_arm_bar.png',
                'Stage A (SELECTION, physical oracles, full depth): spatial {4x4, 16x16} x angular {1, 4x4, 8x8 sub-bins} on the CAR-16 support',
                'Approved 3 % gate quantities of every physical oracle arm over the contact-valid SELECTION views: full-gate pass count, total R1L failing '
                'windows, mean near-floor bias (dashed = +-3 %) and innermost-ring |bias|. J{K}_{Ka}: support patches at K x K cells with Ka x Ka sub-bins; '
                'CAR / CARA{Ka}: the WL115 CAR blend (with sub-bins).')
    capS = dec.get('summary_capture_views', {})
    bar_summary(out, capS, ('J16_1', 'Q16_1', 'J16_4', 'Q16_4', 'J16_8', 'J16_8h0', 'J16_8h1', 'CARA8'),
                'stageA_capture_views_uniform_vs_camera_conditioned_measure_bar.png',
                'Stage A capture views: uniform-measure (camera-independent) vs camera-conditioned (diagnostic) tables at the same resolution; J16_8h0/h1 = parity half tables',
                'Projection-measure attribution on the 8 capture views: J16_Ka (uniform U measure) vs Q16_Ka (camera-conditioned query-weighted measure, '
                'a diagnostic upper bound that depends on the camera); J16_8h0 / J16_8h1 read out the two independent half tables (estimator noise).')
    D = dec.get('decomposition', {})
    for Ka, d in D.items():
        ks = [k for k in ('R1L_failing_total', 'near_bias_mean', 'ring0_abs_mean', 'lifted_near_abs_mean', 'all_pass') if k in d]
        if not ks:
            continue
        fig, axs = plt.subplots(1, len(ks), figsize=(4 * len(ks), 3.6))
        for ax, k in zip(np.atleast_1d(axs), ks):
            v = d[k]; parts = ('spatial', 'angular', 'joint', 'interaction')
            sc = 100 if k not in ('R1L_failing_total', 'all_pass') else 1
            ax.bar(parts, [sc * v[p] for p in parts], color=['#e8a9c4', '#2a78d6', '#6250d6', '#9a9a9a'])
            ax.axhline(0, color='k', lw=0.6); ax.set_title(f'{k} (base J4_1 = {sc * v["base_J4_1"]:.3g})', fontsize=8)
            ax.tick_params(axis='x', labelsize=8)
        fig.suptitle(f'Stage A attribution relative to the nested 4 x 4 table (angular level {Ka}): spatial = J16_1 - J4_1, angular = J4_{Ka[2:]} - J4_1, joint = J16_{Ka[2:]} - J4_1', fontsize=9)
        save(fig, out, f'stageA_spatial_angular_joint_interaction_decomposition_{Ka}_bar.png',
             f'Change of each gate quantity relative to J4_1 (support patches at the nested 4 x 4 resolution without angular sub-bins), split into the spatial-only, '
             f'angular-only and joint changes and their interaction (joint - spatial - angular), angular level {Ka}. Percent units for biases; counts otherwise.')
    q = rd(root / 'analysis' / 'stageA_queries.json')
    if q and 'error' not in q:
        tags = list(q)
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
        for tag in tags:
            axs[0].plot(range(4), q[tag]['sphere']['row_share'], marker='o', label=tag)
            axs[1].plot(range(4), q[tag]['sphere']['fz_quarter_share'], marker='o')
            axs[2].plot(range(4), [100 * x for x in q[tag]['sphere']['Q_over_U_minus1_by_fz_quarter']], marker='o')
        axs[0].set_title('sphere support patches: share of event-2 queries per bin z-row (0 = grazing)', fontsize=8); axs[0].set_xlabel('bin z-row')
        axs[1].set_title('share per within-bin fz quarter (Ka = 4)', fontsize=8); axs[1].set_xlabel('fz quarter')
        axs[2].set_title('camera-conditioned / uniform table - 1 (%), query weighted, per fz quarter', fontsize=8); axs[2].set_xlabel('fz quarter')
        axs[0].legend(fontsize=6)
        save(fig, out, 'stageA_event2_query_distribution_on_sphere_support_by_bin_row_and_within_bin_fz_line.png',
             'Event-2 query distribution on the sphere support patches at the 8 capture views (camera-conditioned capture counts; light independent): '
             'share per bin z-row and per within-bin fz quarter, and the query-weighted relative difference between the camera-conditioned and the '
             'uniform-measure 16 x 16 x 4 x 4 tables per fz quarter.')
    tr = dec.get('tracking_R7', {})
    rows = []
    for s, arms_ in tr.items():
        for a, per in arms_.items():
            for vn, x in per.items():
                rows.append((s, a, vn, x['slope'], x['corr']))
    if rows:
        arms_l = sorted({r[1] for r in rows})
        fig, ax = plt.subplots(figsize=(12, 4))
        for i, a in enumerate(arms_l):
            v = [r[3] for r in rows if r[1] == a]
            ax.scatter([i] * len(v), v, color=COL.get(a, '#888'), s=18)
        ax.axhspan(0.9, 1.1, color='#cfe8cf', alpha=0.5); ax.set_xticks(range(len(arms_l))); ax.set_xticklabels(arms_l, rotation=45, fontsize=8)
        ax.set_ylabel('R7 slope of the predicted near-HIGH change vs the reference change'); ax.set_title('Stage A R7 tracking (SELECTION sequences; band = 1 +- 0.1)', fontsize=9)
        save(fig, out, 'stageA_R7_tracking_slopes_by_oracle_arm_dots.png', 'R7 slope per tracked SELECTION sequence and view for every physical oracle arm; green band = the approved 1 +- 0.1.')


# ------------------------------------------------------------------------------------------------------------ Stage B
def fig_stageB(root, out):
    tz = rd(root / 'analysis' / 'stageB_tensor.json'); dec = rd(root / 'analysis' / 'stageB_decision.json')
    if tz is None:
        skipped.append('stageB tensor'); return
    import tracer116 as T6
    re = tz['rung_errors']
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, r in re.items():
        J = [T6.nbasis(n) for n in T6.LADDER]
        ax.plot(J, [100 * r[n] for n in T6.LADDER], marker='o', label=key)
        ax.axhline(100 * r['truth_half_noise'], ls=':', lw=0.8, color=ax.lines[-1].get_color())
        ax.axhline(100 * r['CAR_no_modulation'], ls='--', lw=0.8, color=ax.lines[-1].get_color())
    for n, J in zip(T6.LADDER, [T6.nbasis(n) for n in T6.LADDER]):
        ax.annotate(n, (J, ax.get_ylim()[0]), fontsize=6, rotation=90, va='bottom')
    ax.set_xlabel('coefficients per (child, bin, colour) J'); ax.set_ylabel('query-weighted relative L1 vs the 8 x 8 sub-bin truth (%)')
    ax.set_title('Stage B: compact within-bin modulation error vs coefficient count (dashed = no modulation (CAR), dotted = truth half-noise)', fontsize=8)
    ax.legend(fontsize=7)
    save(fig, out, 'stageB_compact_modulation_error_vs_coefficient_count_ladder_line.png',
         'Table-level error of each ladder rung (CAR child value x fitted within-bin modulation) against the explicit 8 x 8 sub-bin physical table, '
         'weighted by the camera-conditioned query counts of the geometry\'s capture view (light independent), per source-probe geometry; dashed: no '
         'modulation (CAR), dotted: half the error between the two independent truth halves (estimator noise).')
    s5 = tz['s5']
    fig, ax = plt.subplots(figsize=(9, 4))
    for key, Ls in s5.items():
        for L, per in Ls.items():
            ax.plot(range(len(T6.LADDER)), [per[n]['ratio'] for n in T6.LADDER], marker='o', label=f'{key} {L}')
    ax.axhline(1.25, color='#b00', ls='--', lw=0.8); ax.set_xticks(range(len(T6.LADDER))); ax.set_xticklabels(T6.LADDER, rotation=45, fontsize=8)
    ax.set_ylabel('e_transfer / max(e_same, e_noise)'); ax.set_title('Stage B s5: modulation fitted under the fixture light applied to an independent probe light', fontsize=9)
    ax.legend(fontsize=6)
    save(fig, out, 'stageB_source_transfer_ratio_of_fitted_modulation_by_rung_line.png',
         'Source-transfer test s5: the query-weighted error of each rung when its geometry-only modulation, fitted under the fixture light, is applied '
         'to the CAR child values of an independent probe light, divided by the same-light fit error (or the truth noise, if larger). Red: the 1.25 rule.')
    sp = tz['spectra']
    fig, ax = plt.subplots(figsize=(9, 4))
    data, labels = [], []
    for cls in ('sphere contact', 'sphere other', 'floor contact', 'floor other'):
        sph, con = cls.startswith('sphere'), cls.endswith('contact')
        v = [x['rank_for_2pct'] for k in sp for x in sp[k] if x['sphere'] == sph and x['contact'] == con]
        if v:
            data.append(v); labels.append(f'{cls} (n={len(v)})')
    if data:
        ax.boxplot(data); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel('rank for 2 % relative Frobenius error')
        ax.set_title('Stage B: per-patch spectrum of the [16x16 children x (64 bins x 64 sub-bins)] luminance table', fontsize=9)
        save(fig, out, 'stageB_patch_spatial_angular_rank_for_2pct_error_by_patch_class_box.png',
             'Rank needed for a 2 % relative Frobenius approximation of each support patch\'s [child x (bin, sub-bin)] luminance table (fixture light), '
             'by patch class (sphere / floor; contact = max activation >= 0.5).')
    if tz.get('separability'):
        fig, ax = plt.subplots(figsize=(8, 4))
        for key, s in tz['separability'].items():
            ax.plot(np.arange(8), s['fz_profile_query_weighted'], marker='o', label=f'{key} along fz')
            ax.plot(np.arange(8), s['fp_profile_query_weighted'], ls='--', label=f'{key} along fp')
        ax.set_xlabel('within-bin sub-bin index (8 x 8)'); ax.set_ylabel('relative radiance (child-bin mean = 1)')
        ax.set_title('Stage B: query-weighted within-bin profile of the physical HIGH table (support patches)', fontsize=9); ax.legend(fontsize=6)
        save(fig, out, 'stageB_within_bin_physical_profile_along_fz_and_fp_line.png',
             'Query-weighted mean relative profile of the physical 16 x 16 x 8 x 8 table along the bin\'s z coordinate (solid) and azimuth (dashed), per probe geometry.')
    if dec:
        rule = dec['rule']
        rungs = [r for r in rule if rule[r]]
        fig, ax = plt.subplots(figsize=(10, 3.2))
        M = np.array([[rule[r][k] for k in ('s1', 's2', 's3', 's4', 's5')] for r in rungs], float)
        ax.imshow(M.T, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(rungs))); ax.set_xticklabels([f'{r}\nJ={rule[r]["J"]}' for r in rungs], fontsize=7)
        ax.set_yticks(range(5)); ax.set_yticklabels(['s1 gate pass', 's2 R1L', 's3 near bias', 's4 R7', 's5 transfer'], fontsize=8)
        ax.set_title(f'Stage B frozen selection rule per ladder rung (green = satisfied); SELECTED = {dec["SELECTED"]}', fontsize=9)
        save(fig, out, 'stageB_frozen_selection_rule_by_ladder_rung_table.png', 'Which of the frozen selection criteria s1-s5 each ladder rung satisfies on the SELECTION evidence; the first rung satisfying all is selected.')


# ------------------------------------------------------------------------------------------------------------ images / residuals
def view_images(root, tag, sources, refroot):
    """returns (ref [H,W,3], {arm: img}) as two-stream means (LOW + HIGH)."""
    import analyzeB115 as AB
    cls = 'FRESH' if refroot is not None else 'HELD_SEEN'
    st, gb = AB.load_refs(refroot or root, tag, {'cls': cls})
    ref = 0.5 * sum(st[j]['phys_e1'] + st[j]['phys_e2'] + st[j]['phys_h'] + st[j]['phys_c7_12'] + st[j]['phys_c13_24'] for j in range(2))
    imgs = {}
    for sdir, arms in sources:
        for j in range(2):
            p = sdir / f'stream_{tag}_{j}.npz'
            if not p.exists():
                continue
            with np.load(p) as z:
                for a in arms:
                    if f'hl|{a}' in z.files:
                        imgs[a] = imgs.get(a, 0) + 0.5 * (z['ro_e1'] + z['ro_e2'] + z[f'hl|{a}'])
    return ref, imgs, gb


RESIDUALS = []


def collect_residual(tag, ref, imgs):
    for a, im in imgs.items():
        RESIDUALS.append(float(np.abs(lum(im) - lum(ref)).max()))


def image_panel(out, tag, ref, imgs, arms, scale, name, title, caption):
    arms = [a for a in arms if a in imgs]
    if not arms:
        skipped.append(name); return
    n = len(arms) + 1
    fig, axs = plt.subplots(2, n, figsize=(3.1 * n, 6.4))
    tone = lambda x: np.clip((x / (1 + x)) ** (1 / 2.2), 0, 1)
    axs[0, 0].imshow(tone(ref)); axs[0, 0].set_title('reference (full depth)', fontsize=8)
    axs[1, 0].axis('off')
    for i, a in enumerate(arms, 1):
        axs[0, i].imshow(tone(imgs[a])); axs[0, i].set_title(f'{a} (prediction)', fontsize=8)
        im = axs[1, i].imshow(np.sqrt(np.abs(lum(imgs[a]) - lum(ref))), cmap='magma', vmin=0, vmax=math.sqrt(scale))
        axs[1, i].set_title(f'|{a} - reference| luminance', fontsize=8)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=axs[1, :].tolist(), shrink=0.8)
    tv = np.linspace(0, math.sqrt(scale), 5); cb.set_ticks(tv); cb.set_ticklabels([f'{t * t:.3g}' for t in tv])
    cb.set_label('absolute HDR luminance error (shared scale over every residual map of WL116; sqrt mapping)', fontsize=7)
    fig.suptitle(title, fontsize=9)
    save(fig, out, name, caption)


def fig_images(root, out):
    """Reference / prediction / residual panels for representative views of every stage (one shared absolute scale)."""
    import evalE116 as EE
    import stageC116 as SC
    try:
        rung = SC.selection()
    except Exception:
        rung = None
    plan = []
    A = [(root / 'stageA' / 'streams', ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA8'))]
    for tag in ('F0_V0', 'SEQ_A_lift_3_V0', 'SEQ_C_independent_1_W0'):
        plan.append(('A', tag, A, None, ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA8')))
    for tag in ('N9_W0', 'N10_W1', 'N12_W0', 'N13_W2', 'N5_W0', 'N3_W0'):
        refroot = C.ROOT if tag.startswith(('N9', 'N10', 'N11', 'N12', 'N13')) else (C.WL115_ROOT if tag.startswith(('N5', 'N6', 'N7', 'N8')) else None)
        src = [(root / 'stageC' / 'streams', ('PC4_O', 'CAR_O', 'FINE_O', 'CMP_O')), (root / 'stageE', ('B1', 'CAR1', 'CAM1', 'CAM2'))]
        plan.append(('CE', tag, src, refroot, ('PC4_O', 'CAR_O', 'FINE_O', 'CMP_O', 'B1', 'CAR1', 'CAM1', 'CAM2')))
    loaded = []
    for st_, tag, src, refroot, arms in plan:
        try:
            ref, imgs, gb = view_images(root, tag, src, refroot)
        except Exception as e:
            skipped.append(f'images {tag}: {e!r}'); continue
        if not imgs:
            skipped.append(f'images {tag}: no streams'); continue
        collect_residual(tag, ref, imgs); loaded.append((st_, tag, ref, imgs, arms))
    if not loaded:
        return
    scale = max(RESIDUALS)
    for st_, tag, ref, imgs, arms in loaded:
        image_panel(out, tag, ref, imgs, arms, scale, f'stage{st_}_{tag}_reference_and_predictions_with_absolute_residual_maps.png',
                    f'{tag}: full-depth reference, predictions and |prediction - reference| (shared absolute scale)',
                    f'{tag}: tone-mapped full-depth physical reference and method frames (LOW e1 + e2 paired with the reference seeds + the arm\'s HIGH readout; '
                    f'mean of the two 4,096-spp streams) and their absolute luminance residuals on one absolute scale shared by every residual map of this worklog '
                    f'(max {scale:.3g}), sqrt colour map.')


def fig_C_E(root, out):
    dc = rd(root / 'analysis' / 'stageC_decision.json')
    if dc:
        for cls, S in dc['summary'].items():
            bar_summary(out, S, ('PC4_O', 'CAR_O', 'FINE_O', 'J16_8_O', 'CMP_O'), f'stageC_independent_{cls}_gate_summary_by_physical_oracle_bar.png',
                        f'Stage C ({cls}): dense 4x4, CAR-16, explicit joint (CARA8 / hard J16_8) and the selected compact oracle ({dc["rung"]})',
                        f'Approved 3 % gate quantities of the physical oracles on the {cls} contact-valid views.')
    de = rd(root / 'analysis' / 'decision_final.json')
    if de:
        for cls, S in de['summary'].items():
            bar_summary(out, S, ('B1', 'B2', 'CAR1', 'CAR2', 'CAM1', 'CAM2'), f'stageE_{cls}_gate_summary_by_learned_arm_bar.png',
                        f'Stage E ({cls}): learned dense B, learned CAR and learned compact CAM (two paired seeds each)',
                        f'Approved 3 % gate quantities of the learned arms on the {cls} contact-valid views.')
    dy = rd(root / 'analysis' / 'stageF_dynamic.json')
    if dy:
        fig, ax = plt.subplots(figsize=(12, 4))
        arms = ('B1', 'B2', 'CAR1', 'CAR2', 'CAM1', 'CAM2'); x = 0; ticks = []
        for s, d in dy.items():
            for vn in sorted({vn for a in arms for vn in d['tracking_R7'].get(a, {})}):
                for i, a in enumerate(arms):
                    v = d['tracking_R7'].get(a, {}).get(vn)
                    if v:
                        ax.scatter(x + 0.1 * i, v['slope'], color=COL.get(a), s=16, label=a if x == 0 else None)
                ticks.append((x, f'{s}\n{vn}')); x += 1
        ax.axhspan(0.9, 1.1, color='#cfe8cf', alpha=0.5)
        ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks], fontsize=6)
        ax.set_ylabel('R7 slope'); ax.legend(fontsize=7); ax.set_title('Stage F R7 tracking of the learned arms (fixed weights; band 1 +- 0.1)', fontsize=9)
        save(fig, out, 'stageF_R7_tracking_slopes_learned_arms_by_sequence_dots.png', 'R7 slope per sequence and tracked view for the learned arms (fixed trained parameters, no per-state fitting).')
    cost = rd(root / 'analysis' / 'cost.json')
    if cost:
        arms = list(cost['arms'])
        fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
        for ax, (k, t) in zip(axs, (('table_mib', 'HIGH table (MiB)'), ('generator', 'generator (median ms)'), ('frame_512_1spp', '512^2 1-spp frame (median ms)'),
                                    ('edit_to_table', 'edit to new table (median ms)'))):
            v = [cost['arms'][a][k]['median_ms'] if isinstance(cost['arms'][a][k], dict) else cost['arms'][a][k] for a in arms]
            ax.bar(arms, v, color=[COL.get(a, '#888') for a in arms]); ax.set_title(t, fontsize=9)
        fig.suptitle('Stage H cost (local RTX 5080, unoptimised experiment-local Dr.Jit runtime)', fontsize=9)
        save(fig, out, 'stageH_storage_generator_frame_and_edit_cost_by_arm_bar.png', 'Measured table size, generator latency, 1-spp 512^2 frame time and edit-to-table latency per learned arm (median of repeated runs, GPU otherwise idle).')


def main(root, out):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    for f in (fig_stageA, fig_stageB, fig_images, fig_C_E):
        try:
            f(root, out)
        except Exception as e:
            import traceback
            skipped.append(f'{f.__name__}: {e!r} {traceback.format_exc()[-400:]}')
    C.jd({'figures': made, 'skipped': skipped, 'residual_scale': max(RESIDUALS) if RESIDUALS else None}, out / 'figures_manifest.json')
    print('figures', len(made), 'skipped', len(skipped), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])
