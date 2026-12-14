"""Builds protocol132.json (WL132 primary protocol). Edit this file, not the JSON. Status DRAFT until the freeze commit."""
import json
from pathlib import Path

P = {
 'protocol': 'int132_v1', 'status': 'DRAFT', 'date': '2026-12-14',
 'batch': 'WL132 Unified ECRO Framework Integration + Amendment 1 (reconstruction, incorporated before freeze)',
 'design': 'docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md', 'interface': 'experiments/ecro_int132/IFACE132.md',
 'machine': {'placement': 'local RTX 5080 only (owner decision 2026-12-14); nothing in parallel across machines',
             'stacks': {'new': 'C:/Users/dna10/rest_rt117_venv (Mitsuba 3.9.1, Dr.Jit 1.5, torch 2.8) - LR3, XRI',
                        'legacy': 'external/8dna26/.venv-cu128 (Mitsuba 3.5.1, Dr.Jit 0.4.6, torch 2.8) - D01, optics, WL126D',
                        'wsl': 'BMW27 only (Stage F, gated)'}},
 'event_convention': {'R0': 'EMIT = 0 events, LOW = 1-2, HIGH >= 3; every opaque scattering and every dielectric interface interaction is one event; medium propagation is not an event',
                      'native_terms': 'native Single Flight = camera event 3, native Q/P Global = 4+; both inside HIGH',
                      'ownership_rule': 'plan 7.3: any path segment meeting an optical domain is owned by optics (relation / camera continuations / probes terminate, shadow rays occluded)'},
 'stages': {
  'B': {'name': 'native preservation',
        'checks': [
         {'id': 'B1', 'what': 'LR3 integrated native mode vs historical rt117_lr3 B1 / pt114a eager, VDEN_F_10202, stored relation, same machine',
          'tolerance': {'tables_rel_l1': 1.3e-7, 'frames_rel_l1': 1e-7}, 'source': 'experiments/ecro_rt117/protocol/wl117.json'},
         {'id': 'B2', 'what': 'EMIT addition in LR3 frames', 'rule': 'reported as an intended correction; LOW/HIGH unchanged'},
         {'id': 'B3', 'what': 'regression suites through regress132.py --run stageB with their frozen tolerances',
          'inherited_known_failures': ['test117_lr3 T3', 'test117_lr3 T8 (cross-device, WL118A)']},
         {'id': 'B4', 'what': 'scene86 dynamic parity (WL100 / rt101 arm A vs B)'},
         {'id': 'B5', 'what': 'XRI group A historical vs group B integrated native: RAW / U / G / T bitwise; D research control only'},
         {'id': 'B6', 'what': 'WL126D authenticated H2 regression through the framework on the WL86 room (regress132_auth126d)'},
         {'id': 'B7', 'what': 'WL128 / WL130 / WL130A optical regressions (regress132_t130, tests128/130/130a)'}]},
  'C': {'name': 'LR3 H2', 'scene': 'LR3 (living-room-3, glass removed), N = 8051 patches, K = 512',
        'data': {'root': 'results/ecro_lr3_114a/primary/data', 'train': '128 items x 4 point lights, 64 spp', 'val': '16 items x 4 lights, 2 x 128 spp halves',
                 'test': '1 item x 2 control lights', 'sidecar_samples_per_patch_bin': 4, 'sidecar_seed_rule': 'item light seed + SC_SEED_OFFSET (lr3_132)',
                 'heldout_sidecar_rule': 'val items, independent seed offset, 4 samples per (patch, bin)',
                 'relation': 'results/int132/relation132_lr3.pt (functional, active-node rule M_MIN 0.02)'},
        'arms': {
         'C0': 'physical references: Ref65 (static_V0, 65,536 spp, depth 65, GI = FULL - DI) and Ref7 at V0 640x360 scene emitter; per-(patch, bin) val f2 halves; held-out pointwise probes',
         'C1': 'historical native VDEN_F_10202 (results/ecro_lr3_114c/server/VDEN/F_10202/model.pt, sha256 3efd1573...)',
         'C2': 'integrated native mode with C1 weights (= C1 by Stage B)',
         'C3': 'integrated learned H2 (S = A = 3x3), native coupling, train132 --arm h2, seeds [13201, 13202]',
         'C3s': 'scalar-matched control (S = A = 1), same framework / data / budget / seeds, train132 --arm scalar',
         'Z': 'zero-output baseline',
         'C4': 'C3 checkpoints evaluated with dense coupling (kappa_dense 32 rays per bin) on prospectively fixed receiver cohorts; no retraining'},
        'budget': {'steps': 24000, 'recipe': 'VDEN (train114c schedule)', 'val_every': 1000, 'ckpt_every': 2000, 'deterministic': False,
                   'probe': {'steps': 3000, 'seed': 13201, 'arms': ['h2', 'scalar'],
                             'qualify_rule': 'both arms complete without dead-stop; gate127 clauses reported; h2 val bin-mean whole rel L1 at 3000 <= 1.25 x scalar at 3000; head_phi gradient non-zero; no NaN'}},
        'c4_cohorts': {'file': 'experiments/ecro_int132/protocol/c4_cohorts132.json', 'sha256_of_lists': 'bc6284afb134... (full in file)',
                       'random': '258 patches, object-stratified, seed 13241', 'near': '256 patches with the smallest median relation hit distance (<= 0.98 cm), >= 25 % valid rays',
                       'selected': '2026-12-14 from geometry.npz only, before any C3 run'},
        'metrics': ['val bin-mean single-flight rel L1 (whole and by class)', 'held-out pointwise within-bin variance explained vs C3s',
                    'prediction / target scale', 'V0 rendered HIGH and complete frame vs Ref65 (LDR RMSE, rel L1, masks lr3_masks.npz)',
                    'zero-output fraction, phi entropy / range, gradient norms']},
  'D': {'name': 'D01 mixed scene', 'status': 'TO FREEZE after optical_132 qualification (wave 2)'},
  'E': {'name': 'frozen-weight edits', 'edits': ['LR3 opaque object edit (rebuild policy)', 'D01 dielectric move', 'LR3 light change', 'D01 RGB source change'],
        'status': 'TO FREEZE'},
  'F': {'name': 'BMW27 NoGlass probe', 'gate': 'runs only if V12 >= CONDITIONALLY_SUPPORTED; WL127A stop rules; no full-scale training after a failed gate'},
  'G': {'name': 'resources', 'targets_not_gates_ms': [10, 15, 20]}},
 'verdicts': {
  'labels': ['SUPPORTED', 'CONDITIONALLY_SUPPORTED', 'NOT_SUPPORTED', 'INCONCLUSIVE', 'NOT_TESTED'],
  'V1': 'SUPPORTED iff B1, B3 (except declared inherited failures), B4, B5, B6, B7 pass; CONDITIONALLY if only declared intended corrections differ; else NOT_SUPPORTED',
  'V12': 'TO FREEZE (draft: SUPPORTED iff both C3 seeds non-collapsed, val bin-mean rel L1 <= 1.10 x matched C3s, V0 HIGH LDR RMSE vs Ref65 <= 1.10 x C3s and held-out within-bin variance explained > 0 with paired bootstrap 95% CI excluding 0; CONDITIONALLY if the first three hold and the functional gain does not; NOT_SUPPORTED if collapse or bin-mean > 1.10 x C3s on both seeds; single-seed disagreement -> CONDITIONALLY / INCONCLUSIVE)'},
}
Path(__file__).with_name('protocol132.json').write_text(json.dumps(P, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
print('written')
