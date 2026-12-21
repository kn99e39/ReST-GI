"""WL118L protocol: write (before the primary run) and check (first chain step) the frozen protocol.

    python make_protocol118l.py write <repo> <bmw_xml> <lr3_xml> <arms_dir> <out.json> [dev_record.json]
    python make_protocol118l.py check <protocol.json> <repo> <bmw_xml> <lr3_xml>
    python make_protocol118l.py check-arms <protocol.json> <arms_dir>
"""
import hashlib, json, sys
from pathlib import Path

OWN = ['experiments/ecro_struct118l/' + f for f in ('arms118l.py', 'gen118l.py', 'stats118l.py', 'strat118l.py', 'decide118l.py',
                                                    'render118l.py', 'tests118l.py', 'make_protocol118l.py', 'chain118l.sh',
                                                    'protocol/fixture118c_pred_over_target.json')]
IMPORTED = ['experiments/ecro_lr3_114a/gen114a.py', 'experiments/ecro_lr3_114a/pt114a.py', 'experiments/ecro_bmw118b/gen118b.py',
            'experiments/ecro_bmw118b/fast118b.py', 'experiments/ecro_rt117/env117.py', 'experiments/ecro_lr3_102/mesh102.py',
            'experiments/ecro86/scene86.py', 'experiments/ecro86/protocol/ecro86.json', 'experiments/ecro_stab118c/train118c.py',
            'experiments/ecro_stab118c/stab118c.py', 'experiments/ecro_lr3_114c/loss114c.py', 'experiments/ecro_lr3_102/train102.py',
            'experiments/ecro86/model86.py']

PROTOCOL = {
    'batch': 'WL118L',
    'title': 'Scene-structure attribution of the BMW27 ECRO training collapse',
    'lineage': 'suffix of WL118B / WL118C / WL118D (WL118D unresolved question: what produces the concentrated BMW27 transport, N3)',
    'question': 'Which scene-structure difference between BMW27 (WL118B export) and LR3 makes the unchanged WL114C ECRO training '
                'collapse on BMW27 and not on LR3?',
    'known_mechanism': 'WL118C: VDEN OWN loss x heavy-tailed targets moves the loss optimum to near-zero output (gamma* 0.0007 BMW27 vs '
                       '0.95 LR3); WL118D: 1,024-spp targets still collapse; BMW27 top-0.1 % slots carry 28 % of the energy (LR3 0.8 %)',
    'design': {
        'arms': 'arms118l.py docstring (B0-B7 necessity on BMW27, L0-L3 sufficiency on LR3); one factor per arm; meshes, cameras, '
                'emitters, light intensity, generator, seeds and trainer unchanged',
        'generator': 'gen114a / pt114a deep probe K* = 96 through gen118b (env117 Mitsuba 3.8.0 / Dr.Jit 1.3.1 on LabServer69, '
                     'optimize=False, fast118b symbolic loop, tested equal to the original loop: T3)',
        'data_per_arm': {'train': '12 items x 4 lights x 64 spp (gen114a seeds)', 'val': '16 items x 4 lights x 2 halves x 128 spp'},
        'light_rule': 'WL114A rule for every arm (same seeds, common random numbers across arms of one scene); B7 adds the near-car test',
        'statistics': 'stats118l.py docstring; primary G = median over val items of gamma* (p = h0, t = h1)',
        'stratified': 'strat118l.py docstring (descriptive; no rule)',
        'training_probe': {'trainer': 'experiments/ecro_stab118c/train118c.py unchanged', 'arm': 'base', 'loss': 'own (VDEN, g 0.5)',
                           'kunit': 'rule', 'items': 12, 'steps': 600, 'horizon': 24000, 'seeds': [10202, 10203],
                           'flags': '--no-term-grads (instrumentation only)'},
        'rules': 'decide118l.py docstring',
        'previews': 'render118l.py (illustration only)',
    },
    'machine': 'LabServer69 RTX 3090 24 GB (owner: "69 써봐", 2026-12-21)',
    'stops': ['chain stops before generation: protocol / code hash mismatch, arm XML hash mismatch, any focused test failing',
              'an arm whose generation fails twice (crash, non-finite target, 4 h timeout) is marked GEN_FAILED; the chain goes on',
              'a training run that fails twice (crash, OOM, non-finite gradient stop, 1 h timeout) is marked TRAIN_FAILED; the chain goes on',
              'technical failures are never scientific outcomes: decide118l classifies such arms INCOMPLETE (B0 or L0 INCOMPLETE makes '
              'every verdict INCOMPLETE); there is no rerun after the freeze without a recorded amendment'],
    'kunit_note': 'k rule for every arm and both scenes (train118c --kunit rule). WL118C used the k rule for its 12-item BMW27 runs; '
                  'its 12-item LR3 runs (the T5 fixture) used k = 1, so L0 has no 12-item k-rule reference (the 128-item LR3 k-rule '
                  'run A1_lr3_128_krule recovered: 0.857 at step 600)',
    'stack_note': 'WL118B generated the BMW27 data on Mitsuba 3.9.1; this batch generates every arm on env117 Mitsuba 3.8.0 / '
                  'Dr.Jit 1.3.1 (LabServer69). B0 against WL118C (k, prediction / target at steps 1 and 100) is a descriptive '
                  'reproduction record only (decide118l reproduction_vs_118c)',
    'not_changed': 'ECRO model, loss, optimiser, generator estimator, patch rule, light intensity; no candidate fix is tested',
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hashes(repo, files):
    return {f: sha(Path(repo) / f) for f in files}


def write(repo, bxml, lxml, arms_dir, out, dev=None):
    p = dict(PROTOCOL)
    p['code_sha256'] = hashes(repo, [f for f in OWN if not f.endswith('chain118l.sh') or (Path(repo) / f).exists()])
    p['imported_sha256'] = hashes(repo, IMPORTED)
    p['sources'] = {'bmw': {'path_on_69': '~/bmw27_scenes/scene_v2_original/scene_bmw118b.xml', 'sha256': sha(bxml)},
                    'lr3': {'path_on_69': '~/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml', 'sha256': sha(lxml)}}
    man = json.loads((Path(arms_dir) / 'arms.json').read_text())
    p['arm_xml_sha256'] = {a: e['xml_sha256'] for a, e in man['arms'].items()}
    p['arm_n_changes'] = {a: e['n_changes'] for a, e in man['arms'].items()}
    if dev:
        p['development_record'] = json.loads(Path(dev).read_text())
    Path(out).write_text(json.dumps(p, indent=1))
    print('written', out)


def check(proto, repo, bxml, lxml):
    p = json.loads(Path(proto).read_text())
    bad = [f for f, h in {**p['code_sha256'], **p['imported_sha256']}.items() if sha(Path(repo) / f) != h]
    if sha(bxml) != p['sources']['bmw']['sha256']:
        bad.append('bmw source xml')
    if sha(lxml) != p['sources']['lr3']['sha256']:
        bad.append('lr3 source xml')
    print('PROTOCOL_CHECK', 'OK' if not bad else 'MISMATCH', bad)
    sys.exit(1 if bad else 0)


def check_arms(proto, arms_dir):
    p = json.loads(Path(proto).read_text())
    man = json.loads((Path(arms_dir) / 'arms.json').read_text())
    bad = [a for a, h in p['arm_xml_sha256'].items() if man['arms'].get(a, {}).get('xml_sha256') != h or sha(Path(arms_dir) / a / 'scene.xml') != h]
    print('ARMS_CHECK', 'OK' if not bad else 'MISMATCH', bad)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'write':
        write(*sys.argv[2:8])
    elif cmd == 'check':
        check(*sys.argv[2:6])
    elif cmd == 'check-arms':
        check_arms(*sys.argv[2:4])
