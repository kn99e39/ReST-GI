"""Writes protocol/oc120.json: the frozen WL120 (OCQ v1) protocol (hypotheses, candidate, arms, views, budgets, seeds, rules, stops,
chain stages, development exposure, code and input hashes).  Run before the freeze; with DEV 0 the chain refuses to start unless the
deployed code matches code_sha256 / imported_code_sha256."""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import verdicts120 as V  # noqa: E402
import views120 as W  # noqa: E402

CODE = sorted([p for p in HERE.glob('*.py')] + [HERE / 'chain120.sh'])
IMPORTED = ['ecro_d01b/tracer_b.py', 'ecro_d01b/common_b.py', 'ecro_d01b/lens_b.py', 'ecro_d01b/lens_analytic_b.py', 'ecro_d01b/src_b.py',
            'ecro_d01b/analyzeD_b.py', 'ecro_d01b/stats_b.py', 'ecro_d01/tracer_d01.py', 'ecro_d01/common_d01.py']
RULE_FUNCS = ('z_fw', 'material', 'contract', 'ref_ok', 'jackknife_row', 'b_gate', 'o_contract_scan', 'label_optical', 'h_map',
              'h_map_practical', 'input_sufficiency', 'combine', 'output_sufficiency', 'practical_arms', 'h_eff', '_pairs_judge', 'lens_rois',
              'h_reuse', 'h_compose', 'lens_transfer', 'phase1')
INPUT_FILES = ['rest_d01/primary/C/exc.npz', 'rest_d01b/primary/C/f1exact_sph_L1.npz', 'rest_d01b/primary/C/f1exact_lens_L1.npz',
               'rest_d01b/primary/C/dict_sph.npz', 'rest_d01b/primary/C/chain_sph_L1_s1191460001.npz',
               'rest_d01b/primary/C/op_sph_coarse_in_coarse_m1.npz']

DEV_EXPOSURE = [
    {'run': 'dev120.py smokes', 'regime': 'development seeds (base 1209000000), 4-64 spp', 'views': 'S_V0, LZ_V0, M_V0, L_V0, LZ_VCL',
     'seen': 'ROI-mean ratios of OCQ arms to WL119B pt (S_V0 floor caustic ocq_S1 0.969 / S2 0.997 / S4 1.001; coarse_m1 map 0.902; '
             'LZ_VCL focal / annulus / floor_near ratios)', 'changed_after': 'external ladder, H_MAP byte rule details, lens ROI choice'},
    {'run': 'development chains 1-3, devB3, devdbg', 'regime': 'development seeds (+80), 1/16 budget (32 spp per seed: one launch, so every '
     'row used the block-bootstrap fallback)', 'views': 'all 19 views of the time',
     'seen': 'GATE1 rows (S_VCS floor caustic: G 0.13-0.48, ocq_S1 0.091, S2 0.022, S4 0.007; m1_spr_m4 0.041, m1_f8_m4 0.025; S_VCC '
             'ceiling ocq_S1 0.53 / S2 0.24 / S4 0.12), descriptive rows (LZ_VTL through_focal c1_S1 0.44 / c1_S4 0.10 / c1_Ddd1 0.03; '
             'LZ_VCL annulus ocq_S1 0.062 / ocq_S4 0.007 / lens G 0.31 / 0.20 / maps 0.035 / 0.024; LZ_rot_VCL maps 0.027 / 0.016; '
             'M_V0 ocq_S1 0.001 vs G 0.077), bench ray ratios 0.053 / 0.130, contract-test values',
     'changed_after': 'contract-test tolerances (precision characterisation), external level 8 added (relocation measurement), '
                      'process-pool analysis, concurrency 4'},
    {'run': 'E1 development runs (sphere)', 'regime': 'held-out lights 128-159 (the evaluation lights) with the C8 / F1 / X / EXC / opq '
     'arms on a ray set drawn from default_rng([86001, p0]) (not ECRO\'s state rays), kappa-256 and kappa-1024 dense references and '
     'development push seeds', 'seen': 'C8 1.04-1.09 bin, F1_8 0.66-0.69, X8 0.69-0.71, EXC8 0.70-0.72, opq8 0.34 (bin) / 0.09 (patch), '
     'Cpush (2^22 pairs, bias-only) 0.010 bin / 0.002 patch, dense-reference noise 0.14-0.25',
     'changed_after': 'input interface C8 -> Cpush (design change); the H_COMPOSE (c) rule (written before any Cpush value; later '
                      'rescored as a single realisation at the declared budget NPUSH_D and made CI-based after the pre-freeze review)'},
    {'run': 'pre-freeze adversarial review (5 reviewers + refuters, read-only code review, no new data)', 'regime': 'none',
     'seen': 'no new measurement', 'changed_after': 'the amendments listed in the pre-freeze notes (rules, references, costs, E1 '
                                                     'scoring, state rays, stops, execution robustness)'},
    {'run': 'development chain 4 (after the first review amendments)', 'regime': 'development seeds (+80), development E1 lights 96-127, '
     '1/8 budget (2 launches per seed: the jackknife path exercised)',
     'seen': 'GATE1 rows (S_VCS floor caustic ocq_S1 0.097 / S2 0.024 / S4 0.006 / S8 0.002, m1_coarse_m1 0.155, m1_coarse_m4 0.174, '
             'm0_coarse_m1 0.394, practical map arms 0.19-0.22, G f8_m4 0.150 / spr_m16 0.194; S_VCC ceiling ocq_S1 0.53 / S2 0.23 / '
             'S4 0.09 / S8 0.018); E1 on the development lights (sphere Cpush_D 0.044 / opq8 0.337 / C8 1.13 at bin level; lens Cpush_D '
             '0.021 / opq8 0.350 / C8 2.20); bench ray ratios (exact 0.05-0.30, map 0.01-0.08); final labels at that budget (optical '
             'NOT_SUPPORTED from O / reference contract failures on small-share ROIs, H_REUSE NOT_SUPPORTED under the label-preservation '
             'rule, H_MAP / input INCONCLUSIVE, H_EFF CONDITIONAL)',
     'changed_after': 'H_REUSE re-defined as reused vs rebuilt (MAPS_REBUILT reuse-control maps, REUSE_MARGIN) after the label-preservation '
                      'rule failed on configuration-dependent adequacy (S_moved m1_coarse_m4, LZ_rot m1_L72_m4) with T7 / T11 passing; '
                      'D1 / D2 concurrency 4 -> 6'},
    {'run': 'full-budget development check', 'regime': 'development seeds (+80; stored dev = 1), 512 spp = 16 launches per seed',
     'views': 'S105_V0, L_V0, S_moved_V0',
     'seen': 'every material ROI passed the O and reference contracts (e.g. L_V0 ceiling ocq_x 0.031 +- 0.088, energy 0.979 +- 0.019); '
             'S_moved_V0 receiver ROIs m1_coarse_m4 0.070-0.075 (INADEQUATE), m1_spr_m4 0.011',
     'changed_after': 'none (it showed the 2-launch jackknife SE of chain 4 to be the cause of its contract failures)'},
    {'run': 'development chain 5 (the reuse-control maps added)', 'regime': 'development seeds, 1/8 budget, D1 / D2 at 6 processes',
     'seen': 'GATE1 as chain 4 (b_gate passed; H_MAP / input INCONCLUSIVE); in D2 six lens camera passes filled the 24 GB GPU and two '
             'LZ_moved_VCL passes hung (100 % CPU, 0 % GPU) for four hours; the same passes run alone finished in 30-50 s',
     'changed_after': 'runner: GPU-memory budget scheduling (lens camera passes 5 GB, sphere 3.3 GB, budget 20.5 GB) and a 2 h job '
                      'timeout; chain: long steps in the background with wait (signals handled at once)'},
    {'run': 'second adversarial review (4 reviewers + refuters on the amended code; no new data)', 'regime': 'none',
     'seen': 'no new measurement', 'changed_after': 'lens decision ROIs restricted to the launch-jackknife support, O scan restricted '
                                                     'to reference-qualified jackknife rows, optical label and Phase-1 blocker attribution, '
                                                     'STOP_MAP consequences implemented, per-object reuse pairs, unique per-view seed keys, '
                                                     'explicit OC120_DEV, DEV 0 only at SCALE 1, protocol input hashes, hidden temporaries, '
                                                     'failed final analysis -> FAILED'},
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def main():
    import os
    os.environ.setdefault('OC120_DEV', '0')
    import jobs120 as J
    import plan120 as PL
    import e1_120 as E1
    import bench120 as BE
    import runner120 as RU
    P = {
        'batch': 'WL120', 'name': 'Optical Correspondence-based Transport Representation (OCQ v1)', 'class': 'regular numbered batch',
        'brief_identifier_note': "The owner's brief is titled WL110; the owner renamed the batch to WL120 on 2026-12-06 "
                                 "('내가 번호를 잘못 지정했네. 다음 작업은 110이 아니라 120으로 명명하도록 해').",
        'branch': 'ecro_dielectric', 'worktree': '.claude/worktrees/d01', 'lineage': 'XDT / WL119 -> WL119A -> WL119B -> WL120',
        'design': 'docs/plans/OPTICAL_CORRESPONDENCE_DIELECTRIC_V1.md',
        'hypotheses': {
            'H_OC_principal': 'For a smooth dielectric object, the dielectric outgoing-radiance tables and the cell-uniform excursion operator '
                              'are replaced by an object-local optical correspondence through which every dielectric-surface HIGH read is '
                              'routed to the external representation at its pre-image states.',
            'H_MAP': 'Optical correspondence reduces transport information loss relative to cell averaging (compressed correspondence vs '
                     'radiance grid, object-local storage matched, common exact-external input).',
            'H_EFF': 'The representation provides a meaningful quality-versus-cost advantage with its own constructible (practical) '
                     'external field, the refined field counted in the ECRO slot form, the added query rays bounded.',
            'H_REUSE': 'Its intrinsic optical state remains reusable across source changes, supported rigid geometry edits and external '
                       'geometry changes without rebuild.',
            'H_COMPOSE': 'It remains compatible in principle with learned external-scene transport without explicit higher-order GI.',
            'level_8_rationale': 'The 3.125 cm external level is a measurement of where the resolution requirement relocates (the ceiling '
                                 'reads see the floor caustic through the sphere; the through-lens receivers keep the room layout); it is '
                                 'not a rescue: a refined level can only give CONDITIONAL (relocated) input / output sufficiency, and its '
                                 'slot-form storage (6.6 MB at 6.25 cm, 27.9 MB at 3.125 cm) exceeds the H_EFF storage bound.'},
        'candidate': {
            'object_local_state': 'exact: the object geometry + IOR (in-scene traversal of its own surface); compressed: object-frame maps '
                                  'm0 (slot-centre pre-image rays and throughputs of the stored transmission branches) and m1 (+ central-'
                                  'difference derivatives in the four slot coordinates over the stencil nodes whose exit states are valid; a '
                                  'branch absent at a node enters with tau = 0, its stored ray continuing the grazing refraction at a TIR '
                                  'node: the linearisation error at branch-topology changes is measured, not repaired) on the WL119B slot '
                                  'layouts; the external reflection is always evaluated exactly',
            'kmax_internal_reflections': J.CR.KMAX, 'tau_cut': J.CR.TAU_CUT, 'stored_transmission_branches': J.CR.NB_MAP,
            'class2_read': 'one branch per probe sample with probability tau_b / sum tau, its pre-image external ray, the first external hit '
                           'r: 0 if r is the emitter (camera event 2 = LOW) or nothing, else r total outgoing radiance from the external '
                           'representation (Lambert point estimator: NEE + R1 gather counting events >= 2); unrouted throughput (residual '
                           'after KMAX internal reflections + lost) is recorded per pixel',
            'external_contracts': {'E-exact': 'point evaluation at r (oracle / correctness control; not a deployable input)',
                                   'E-l': 'uniform point in r room cell at level l in (1, 2, 4, 8) = 25 cm (ECRO layout), 12.5, 6.25, 3.125 cm '
                                          '(an idealised room table at that layout: the information limit of the layout, not the error of '
                                          'ECRO\'s built or learned field)',
                                   'E-d / E-dd (diagnostics)': 'exact direct / exact direct + exact dielectric-direct at r, rest cell-averaged'},
            'input_interface': f'Cpush_D: the light-side push through the exact correspondence at the declared deployable budget of '
                               f'{E1.NPUSH_D} light-object pairs per light deposits the first-event dielectric field into room patch x '
                               f'incident bin; C8 (receiver-side gather on ECRO\'s own state rays) and Cpush at {E1.NPUSH} pairs are '
                               f'descriptive',
            'not': 'no LOW change (R1, Q unchanged); no emitter inside a HIGH read; no external higher-order tracing in the read; no fitting '
                   'or learning'},
        'roles': {'P': 'Mitsuba path reference (WL119A/B; new for LZ_rot_VCL: Q vs P per ROI, WL119B Stage A rule)',
                  'exact_read': 'pt120 (OCQ family reference; WL119B pt semantics; qualified against the camera Q on the same reads)',
                  'G': 'WL119B SA probes (glass tables at (level, m))', 'X': 'EXC / X(s_conv) / F1_exact senders (input estimand only)',
                  'O': 'ocq_x', 'C': 'ocq_S<l>, m1 / m0 maps, map x S<l>'},
        'views': {v: {'fixture': f, 'camera': c, 'G_variants': [x[0] for x in g], 'record': rec, 'maps': ms, 'class1_diagnostic': c1,
                      'role': role} for v, (f, c, g, rec, ms, c1, role) in W.VIEWS.items()},
        'new_fixture': {'LZ_rot': W.ROT}, 'maps_full': W.MAPS_FULL, 'maps_reuse': W.MAPS_REUSE,
        'map_interactions': {f'{a}|{b}|{c}': list(v) for (a, b, c), v in W.INTERACT.items()},
        'camera_buckets_kept': J.KEEP,
        'budgets': {'camera_pass_spp': PL.SPP, 'launch_spp': 32, 'seeds_per_view': 2, 'K_probe_samples_per_read': W.K,
                    'external_levels': list(W.LEVELS), 'class1_levels': list(W.C1_LEVELS), 'reference_spp_per_pass': PL.REF_SPP,
                    'reference_passes': 4, 'E1_kappa_dense': E1.KD, 'E1_push_pairs_per_light_deployable': E1.NPUSH_D,
                    'E1_push_pairs_per_light_bias_level': E1.NPUSH, 'E1_lights': 'C2 128-159 (development: 96-127)',
                    'bench_views': list(BE.BENCH_VIEWS)},
        'execution': {'runner_gpu_budget_gb': RU.GPU_BUDGET_GB, 'runner_job_timeout_s': RU.JOB_TIMEOUT_S,
                      'runner_gpu_cost_gb': 'lens camera pass 5.0, other camera pass 3.3, e1 3.5, bench 6.0, mapbuild 3.0, ref 2.5, '
                                            'contract 3.0 (estimates from development chains 4-5)',
                      'evidence_regime': 'DEV 0 requires SCALE 1; OC120_DEV must be set explicitly; the code is re-verified against this '
                                         'protocol before every stage'},
        'seeds': {'formula': 'seed120(kind, key, idx) = 1201000000 + base(kind) * 1e6 + (key % 997) * 1000 + idx; key = views120.view_key '
                             '(crc32(view) mod 997, probed to be unique over the views) for the per-view kinds, crc32(object) for E1, 1 for '
                             'contract / bench; development: base + 80 (OC120_DEV=1)',
                  'view_keys': W.VIEW_KEY, 'bases': W.SEED_BASE,
                  'state_rays': 'ECRO\'s own state rays: tracer_d01.Ctx.state_rays draws default_rng(86001) over N x K lanes, reproduced '
                                'lane by lane (e1_120.ecro_state_uniforms)'},
        'statistics': 'WL119B Stage D (analyzeD_b): debiased block metric, two camera seeds as replicas, launch jackknife SE (block bootstrap '
                      'fallback below 20 full blocks or 2 launches per seed), three-state rule at tol 0.05 with SE <= 0.015 for ADEQUATE, '
                      'support gate D1; a non-finite eps is NOT_EVALUABLE; references: pt120 for OCQ arms (independent random streams), '
                      'WL119B pt for G arms (WL119B common random numbers), c1_pt1 for class-1 arms; materiality: class-2 (class-1) share '
                      'of the camera\'s R1 HIGH >= 0.01; contract scans (O, reference) on the material ROIs with launch-jackknife support '
                      '(>= 20 full blocks, >= 2 launches per seed; ROIs below it are listed, descriptive): pt120 vs the camera\'s class-2 '
                      'HIGH, and c1_pt1 vs the camera\'s class-1 HIGH on the through ROIs, at a familywise Bonferroni z; O only where the '
                      'reference is qualified; paired differences by metric_diff against pt120; E1: pooled relative RMS with a bootstrap '
                      'over lights, paired for differences',
        'descriptive_estimands': {
            'E_cam': 'per arm row eps_cam = the class-2 error relative to the complete camera image (the complete transport with the '
                     'arm\'s class-2 HIGH substituted); rendered as matched-exposure images by fig120',
            'var_ratio': 'per arm row: launch variance of the arm / of its reference on the same camera paths (sampling-variance cost at '
                         'equal sample budget)',
            'shares': 'per ROI: class-1 / class-2 share of HIGH, HIGH share of the total, camera TIR and F4c shares of the total, the '
                      'TIR-branch share of the class-2 read (ocq_x_tir), the unrouted throughput share'},
        'controls': {
            'index_matched_null (M_V0, LZ_M_VCL)': 'scene-level null criterion: O (ocq_x vs pt120) satisfies its contract on every scanned '
                                                    'ROI (o_contract_scan, part of the optical label); T5 is the synthetic null test',
            'opaque (O_V0)': 'descriptive: camera decomposition (class shares) and the matched-exposure render; OCQ does not apply',
            'slab (L_V0)': 'O contract (o_contract_scan) and descriptive ocq_S<l> rows; no G layout exists',
            'IOR 1.05 (S105_V0)': 'O contract and descriptive rows (near-critical TIR geometry)',
            'existing ECRO built / learned fields': 'not read (Phase 2): the E-l arms are idealised cell averages at the ECRO layout'},
        'rules': {k: getattr(V, k).__doc__ for k in RULE_FUNCS},
        'constants': {'tol': 0.05, 'se_max_adequate': 0.015, 'S_G_MAX_bytes': V.S_G_MAX, 'ray_budget': V.RAY_BUDGET,
                      'compose_margin': V.COMPOSE_MARGIN, 'reuse_margin': V.REUSE_MARGIN, 'class2_share_min': V.CLASS2_SHARE_MIN,
                      'familywise_alpha': V.FW_ALPHA, 'maps_rebuilt_reuse_control': W.MAPS_REBUILT,
                      'contract_energy': V.CONTRACT_E, 'contract_signed_sq_floor': V.CONTRACT_SSQ, 'gated': V.GATED,
                      'lens_views': V.LENS_VIEWS, 'through_rois': V.THROUGH_ROIS, 'reuse_maps_sphere': V.REUSE_MAPS_SPH,
                      'reuse_maps_lens': V.REUSE_MAPS_LENS, 'phase1_required': {k: sorted(v) for k, v in V.REQUIRED.items()}},
        'storage_rule': 'unique stored values x 4 bytes: G cells x 64 m x RGB; maps their arrays (H_MAP: object-local values only); H_EFF: '
                        'the refined external room field at level l in the ECRO slot form (l^2 - 1) x 576 cells x 64 bins x RGB beyond the '
                        'existing 25 cm tables, plus the map bytes (the isotropic Lambert form is reported, not used)',
        'stops': {'STOP_B': 'a contract test fails (any fixture: one candidate), or O / pt120 (vs WL119B pt and vs the camera) fail the '
                            'correctness contract on a gated ROI: semantics not established; the chain stops',
                  'STOP_MAP': 'H_MAP NOT_SUPPORTED at GATE1 (no SUPPORTED / CONDITIONAL map and every map within S_G_MAX dominated by a grid '
                              'of equal or smaller storage): the compressed maps stop as candidates (excluded from H_EFF, the practical '
                              'frontier, STOP_ORACLE and lens (ii); H_REUSE, which concerns the stored maps, NOT_RUN); the chain continues '
                              'with the exact-traversal configuration',
                  'STOP_INPUT': 'input sufficiency NOT_SUPPORTED at GATE1 (no external level up to 3.125 cm adequate, each INADEQUATE '
                                'somewhere): the required incident field is unavailable; the chain stops',
                  'STOP_ORACLE': 'final: no practical configuration (ocq_S<l>, map x S<l>) is ADEQUATE on every gated ROI: any advantage '
                                 'depends on the oracle external field (label marker)',
                  'STOP_REUSE': 'final: the final H_REUSE label (after the stop overrides) is NOT_SUPPORTED (label marker)',
                  'STOP_EXPLICIT': 'not a runtime test: the deployment-form read is one geometric external ray per sampled branch plus a '
                                   'lookup of the external representation (bench120); it holds by construction',
                  'effect': 'a chain stop ends the candidate: the remaining stages are NOT_RUN; the final analysis labels what exists'},
        'chain': ['B contract (1 proc)', 'M maps incl. the reuse-control rebuilds (2)', 'D1 gated camera passes S_V0 / S_VCS / S_VCC x 2 '
                  'seeds (up to 6, GPU-memory budget)', 'GATE1 (CPU)', 'D2 remaining camera passes, LZ_rot_VCL references, E1 sph / lens '
                  '(up to 6, GPU-memory budget)', 'E costs alone (1)', 'final analysis (a failure -> FAILED) + figures + raw-result sha256'],
        'labels_not_run_by_design': {'rough': 'NOT_RUN (the delta correspondence contract excludes rough dielectrics)',
                                     'ecro_compatibility': 'NOT_RUN (Phase 2)', 'learned_integration': 'NOT_RUN (Phase 2)'},
        'development_exposure': DEV_EXPOSURE,
        'environment': {'machine': 'LabServer69 RTX 3090 24 GB', 'python': '~/NeuralShaderDemo/external/8dna26/.venv',
                        'mitsuba': '3.5.1 cuda_ad_rgb', 'drjit': '0.4.6', 'torch': '2.3.1+cu121'},
        'inputs_read_only': ['~/rest_d01/primary (WL119A run root, linked as ROOT/wl119a): C/exc.npz',
                             '~/rest_d01b/primary (WL119B run root): C/f1exact_sph_L1.npz, C/f1exact_lens_L1.npz, C/dict_sph.npz, '
                             'C/chain_sph_L1_s1191460001.npz, C/op_sph_coarse_in_coarse_m1.npz'],
        'inputs_sha256': {f: hashlib.sha256((Path.home() / f).read_bytes()).hexdigest() if (Path.home() / f).exists() else 'missing'
                          for f in INPUT_FILES},
        'code_sha256': {p.name: sha(p) for p in CODE},
        'imported_code_sha256': {p: sha(HERE.parent / p) for p in IMPORTED},
    }
    out = HERE / 'protocol' / 'oc120.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(P, indent=1, ensure_ascii=False, default=list), encoding='utf-8')
    print('protocol', out, len(P['code_sha256']), 'code files')


if __name__ == '__main__':
    main()
