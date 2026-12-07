"""WL119B (D01B) reviewer package -> evaluation/119B: review copies of the decision JSONs, the figures, a manifest (sha256), index.html
and its PDF. Run from the repository root after the run root's decision files and figures were copied from LabServer69 into SRC.
  python experiments/ecro_d01b/package_b.py SRC [OUTCOME_TXT]
    SRC          local copy of the run root (results/ is gitignored)
    OUTCOME_TXT  optional plain-text outcome paragraph for the summary box"""
import hashlib, html, json, os, shutil, subprocess, sys
from pathlib import Path

E = Path(os.environ.get('D01B_PKG_OUT', 'evaluation/119B'))
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
CAPTIONS = {
    'stageA_new_fixture_views_reference_vs_complete_estimator_renders_matched_exposure.png':
        'Row 1: Mitsuba path reference (4 passes). Row 2: the complete estimator Q (total, 2 seeds). One matched exposure. Row 3: Q minus reference (RGB sum) on one signed sqrt scale shared by all panels.',
    'stageA_low_and_high_share_of_receiver_radiance_by_counting_rule_and_fixture_view_bars.png':
        'LOW (camera events 1-2) and HIGH (>= 3) share of the ROI radiance of Q under each counting rule (receiver ROI; through-focal ROI for the through-lens views; error bars 2 SE, launch jackknife).',
    'stageA_dielectric_path_family_shares_per_fixture_view_stacked_bars.png':
        'Exclusive path families (priority F5 > F4c > F4 > F3t > F3p > F2 > F1 > F0) as shares of the ROI radiance of Q.',
    'stageA_unaddressable_back_face_high_order_share_by_counting_rule_bars.png':
        'Class-3 (back face) share of HIGH, maximum over ROIs (error bars 2 SE of that ROI; n/a where undefined); the 0.001 address-consistency rule is marked.',
    'stageA_index_matched_sphere_minus_empty_room_low_share_shift_by_counting_rule_bars.png':
        'Null invariance: LOW share of the index-matched sphere minus the empty room per rule and ROI (bars 2 SE; band max(0.003, 2 SE); symlog axis).',
    'stageA_deployable_low_estimator_relative_noise_vs_samples_per_pixel_by_counting_rule_lines.png':
        'Deployable LOW: 8x8-block median relative std over 16 replicas vs samples per pixel, per counting rule (shaded: the stored replica-bootstrap 95 % intervals, which lie below the points).',
    'stageA_through_lens_view_total_and_controlled_reentry_radiance_maps_shared_scale.png':
        'Through-lens view: Q total and its controlled re-entry (F4c) part; one shared sqrt scale for all panels.',
    'stageB_glass_lens_floor_irradiance_mitsuba_light_tracing_vs_analytic_trace_maps_and_difference.png':
        'Floor irradiance (direct + via the lens, first floor hit): Mitsuba light tracing vs the independent exact-geometry trace, and their difference; one shared scale per quantity.',
    'stageB_glass_lens_focal_metrics_mitsuba_vs_analytic_dots.png':
        'Focal metrics, map to map on the same window: analytic value with its tolerance band, and the Mitsuba value with 2 SE of the Mitsuba - analytic difference (pass: the bar reaches the band).',
    'stageC_first_event_glass_response_error_operator_source_measure_factorial_bars.png': 'Debiased error of the cell-uniform first-event predictors vs the exact first event, per operator x source x measure corner (95 % CI).',
    'stageC_source_encoding_resolution_ladder_first_event_error_vs_input_state_size_lines.png':
        'Resolution ladder of the source encoding: converged and deployable sources vs input state size, one line per spatial level (selection lights: 128 C2 + 256 dictionary; 95 % CI).',
    'stageC_first_event_decoder_information_floor_learning_curve_and_locality_bars.png':
        'Information floor: best linear (ridge) decoder from s to the exact first event on held-out dictionary lights (learning curve), the per-patch decoder, and the transfer to room-reflected incident fields (95 % CI).',
    'stageC_glass_single_flight_second_event_information_ladder_bars.png':
        'Glass single flight (light -> room -> glass -> out): bin- and cell-level error of each information rung vs the exact NEE-scope single flight (32 held-out C2 lights, red channel; no CI stored).',
    'stageD_output_representation_candidates_glass_surface_read_error_by_gated_roi_bars.png': 'Output representation candidates (cells x angular sub-bins) on the gated sphere ROIs: debiased error of the cell average vs the exact read (2 SE); dashed 0.05.',
    'stageE_existing_factorization_fit_error_by_arm_and_region_heldout_vs_training_bars.png':
        'Existing ECRO factorization at fixed geometry: held-out and training error per arm and region (mean of 2 seeds, dots: single seeds; last rung); dashed: the tolerance of each region.',
    'stageE_factor_fit_training_loss_longest_rung_per_arm_lines.png':
        'Training loss of the longest rung of every arm (seed 1); dashed: the WL119A group-0 reproduction fit.',
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def f3(x, nd=3):
    if isinstance(x, bool):
        return 'yes' if x else 'no'
    if isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) for v in x):
        return f'{x[0]:.{nd}f} &plusmn; {x[1]:.{nd}f}'
    return '' if x is None else (f'{x:.{nd}f}' if isinstance(x, (int, float)) else html.escape(str(x)))


def cls_of(v):
    v = str(v)
    return ('ok' if v in ('SUPPORTED', 'True', 'ADEQUATE', 'PASS') else 'no' if v in ('NOT_SUPPORTED', 'False', 'INADEQUATE', 'FAIL_capacity', 'FAIL_generalization')
            else 'mid' if v in ('CONDITIONAL', 'INCONCLUSIVE', 'PRECISION_LIMITED', 'NOT_EVALUABLE', 'NOT_RUN', 'UNDECIDED') else '')


def td(v, nd=3):
    return f'<td class="{cls_of(v)}">{f3(v, nd)}</td>'


def main(src, outcome=None):
    src = Path(src); E.mkdir(parents=True, exist_ok=True)
    copies = {'verdicts.json': 'final_verdicts_hypotheses_nine_questions_completion.json',
              'stage0.json': 'stage0_wl119a_reanalysis_class2_by_roi_caustic_rows_ss0_reachability_state_mismatch.json',
              'A/stageA.json': 'stageA_ownership_interface_contract_per_fixture_view_rule_family_null_lens_gates_low_burden.json',
              'B/stageB.json': 'stageB_lens_fixture_photon_maps_vs_analytic_trace_and_camera_check.json',
              'C/stageC.json': 'stageC_source_information_sufficiency_factorial_floors_collisions_ladder_single_flight.json',
              'D/stageD.json': 'stageD_output_representation_contrasts_candidates_selection_validation.json',
              'E/stageE.json': 'stageE_existing_factorization_ladder_arms_attribution_hfac_hopt.json',
              'E/ladder_state.json': 'stageE_ladder_state_per_arm_and_rung.json',
              'chain.log': 'chain_log_labserver69.txt', 'gpu.csv': 'gpu_utilisation_labserver69.csv',
              'raw_results_sha256_labserver69.txt': 'raw_results_sha256_labserver69.txt'}
    out = []
    proto = Path(__file__).resolve().parent / 'protocol' / 'd01b.json'
    shutil.copyfile(proto, E / 'protocol_d01b_frozen.json')
    out.append({'file': 'protocol_d01b_frozen.json', 'from': 'experiments/ecro_d01b/protocol/d01b.json', 'sha256': sha(E / 'protocol_d01b_frozen.json')})
    for s, d in copies.items():
        p = src / s
        if p.exists():
            shutil.copyfile(p, E / d); out.append({'file': d, 'from': f'LabServer69 ~/rest_d01b/primary/{s}', 'sha256': sha(E / d)})
    figs = load(src / 'figs' / 'figures_manifest.json') or {'figures': {}, 'errors': {}}
    for f in figs['figures']:
        shutil.copyfile(src / 'figs' / f, E / f)
    V = load(src / 'verdicts.json') or {}
    commit = 'unknown'
    if (src / 'chain.log').exists():
        for line in (src / 'chain.log').read_text(errors='replace').splitlines():
            if ' START ' in line and 'commit=' in line:
                commit = line.split('commit=')[1].split()[0]
    hyp = ''.join(f'<tr><td>{h}</td>{td((V.get(h) or {}).get("label"))}<td style="text-align:left">{html.escape(str((V.get(h) or {}).get("why") or (V.get(h) or {}).get("rule") or ""))[:400]}</td></tr>'
                  for h in ('H_OWN', 'H_SRC', 'H_EXC', 'H_OUT', 'H_FAC', 'H_OPT'))
    fig_html = '\n'.join(f'<figure><img src="{html.escape(f)}" alt="{html.escape(f)}"><figcaption><b>{html.escape(f)}</b><br>{html.escape(CAPTIONS.get(f, ""))}</figcaption></figure>'
                         for f in figs['figures'])
    links = ' | '.join(f'<a href="{c["file"]}">{c["file"]}</a>' for c in out)
    box = html.escape(Path(outcome).read_text(encoding='utf-8')) if outcome else 'Outcome paragraph not yet written.'
    stops = ', '.join(f'{k}: {v}' for k, v in (V.get('stops') or {}).items()) or 'none'
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL119B reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#1d1d1d;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 8px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
th{{background:#f3f3f3}} td.ok{{background:#e3f2e6}} td.no{{background:#f8e1e1}} td.mid{{background:#fdf3d8}}
.box{{background:#f6f6f6;border-left:4px solid #2a78d6;padding:8px 12px;margin:10px 0;white-space:pre-wrap}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}}}
</style></head><body>
<h1>WL119B (D01B): dielectric transport contract and information sufficiency</h1>
<p>Worklog: docs/worklogs/119B_WORKLOG_DIELECTRIC_TRANSPORT_CONTRACT_AND_INFORMATION_SUFFICIENCY.md. Protocol: experiments/ecro_d01b/protocol/d01b.json
(copy: protocol_d01b_frozen.json). Branch ecro_dielectric; code commit {html.escape(commit)}. Machine: LabServer69 RTX 3090. WL119A verdicts are
retained unchanged; every number here is a new labelled regime. Nothing is adopted or merged; no successor batch is authorised.</p>
<div class="box">{box}</div>
<p>Rule-based stops: {html.escape(stops)}.</p>
<h2>Hypotheses (frozen mapping, verdicts_d01b.py)</h2>
<table><tr><th>hypothesis</th><th>label</th><th>rule / reason</th></tr>{hyp}</table>
<p>Completion: {html.escape(str(V.get("completion")))}</p>
<h2>Figures</h2>
{fig_html}
<h2>Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69 (~/rest_d01b/primary); their sha256 list is raw_results_sha256_labserver69.txt. manifest.json lists every file of this folder with its sha256.</p>
</body></html>'''
    (E / 'index.html').write_text(page, encoding='utf-8')
    man = {'batch': 'WL119B (D01B): Dielectric Transport Contract and Information Sufficiency',
           'machine': 'LabServer69 RTX 3090 24 GB; Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, torch 2.3.1; the RTX 5080 was not used',
           'protocol_file': 'experiments/ecro_d01b/protocol/d01b.json', 'code_commit': commit, 'raw_root': 'LabServer69 ~/rest_d01b/primary',
           'review_copies': out, 'figures': [{'file': f, 'sha256': sha(E / f), 'scale': v.get('scale')} for f, v in figs['figures'].items()],
           'figure_errors': figs.get('errors'), 'note': 'Development runs (dev roots, probes) are not evidence.'}
    pdf = (E / 'index.pdf').resolve()
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', (E / 'index.html').resolve().as_uri()],
                   check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    man['index_html_sha256'] = sha(E / 'index.html'); man['index_pdf_sha256'] = sha(pdf)
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(len(out), 'copies;', len(figs['figures']), 'figures; pdf', pdf.stat().st_size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
