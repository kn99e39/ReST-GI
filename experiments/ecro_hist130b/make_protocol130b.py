"""WL130B protocol (hist130b_v1): written once before primary evidence, then checked by the chain.
  python make_protocol130b.py write   -> protocol/protocol130b.json (refuses to overwrite)
  python make_protocol130b.py check   -> exit 1 unless every implementation file still has its frozen sha256
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common130b as CM  # noqa: E402

CODE = ['common130b.py', 'probe130b.py', 'geom130b.py', 'stack130b.py', 'analyze130b.py', 'tests130b.py', 'package130b.py',
        'make_protocol130b.py', 'chain130b.sh']


def _h(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def code_hashes():
    return {f: _h(HERE / f) for f in CODE}


def imported_hashes():
    """sha256 of every repository module the batch imports (historical tracer / metric stack, WL128-WL130A transport stack), found
    by importing the batch's modules: 'imported unchanged' is then enforced by the check, not only stated."""
    import probe130b, stack130b, analyze130b, geom130b  # noqa: F401
    root = CM.REPO.resolve()
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.suffix == '.py' and root in p.parents and HERE not in p.parents and '.venv' not in str(p) and 'site-packages' not in str(p):
            out[str(p.relative_to(root)).replace('\\', '/')] = _h(p)
    return dict(sorted(out.items()))


def build():
    import analyze130b as A
    import stack130b as STK
    return {
        'protocol': 'hist130b_v1',
        'worklog': 'docs/worklogs/130B_WORKLOG_HISTORICAL_TRANSPORT_INFORMATION_LOSS_REGRESSION.md',
        'batch_class': 'suffix batch of WL130 / WL130A (frozen WL130 checkpoints, WL130A mechanisms, no training)',
        'machine': 'local RTX 5080 (owner placement); one GPU process at a time',
        'question': 'Does the frozen WL130 / WL130A optical transport composition preserve the concentrated transport information that '
                    'the historical native ECRO scalar output chain lost (WL119A sphere floor caustic, WL119B lens through-focal)?',
        'workloads': {'rule': 'per scene, the two historical WL123A Stage B workloads with the most full 8 x 8 blocks in the loss ROI '
                              '(preserved camera masks, geometry only; no error value read), ties by plan order',
                      'sphere': CM.SCENES['sphere'], 'lens': CM.SCENES['lens'], 'camera': CM.WORKLOADS,
                      'loss_roi': CM.LOSS_ROI, 'resolution': CM.RES, 'camera_spp_per_seed': CM.SPP_CAM, 'camera_seeds': CM.N_SEEDS,
                      'probes_per_read': CM.K_PROBE},
        'arms': {'R0': 'independent exact probe (historical ref, exact walk)', 'R1': 'historical native scalar (ECRO SA1m1 + room R1) '
                 'with exact source / local transport', 'R2': 'historical uniform fine oracle (anchor, not a gate)',
                 'R3': 'WL130 composition, physical response B4', 'R4a': 'WL130 composition, frozen learned C2 seed 13001',
                 'R4b': 'WL130 composition, frozen learned C2 seed 13002', 'B0': 'diagnostic WL128 oracle exits on exact atoms'},
        'current_stack': {'arms': STK.ARMS, 'n_half': STK.N_HALF, 'm_per_cell': STK.M_PER_CELL, 'checkpoint_seeds': list(STK.SEEDS),
                          'checkpoints': 'results/mch130/stageT/C2_SMOOTH_seed{13001,13002}.pt (sha256 checked by T5 and SC5)'},
        'matched_families': {'sphere': 'class-2 HIGH reads whose first object event is BOUNCE1 (ev1 == 2): the WL130 BOUNCE family; '
                                       'complement NB1 = coverage gap',
                             'lens': 'class-1 HIGH reads that reach the emitter through exactly one merged object delta interaction '
                                     '(ev1 == 2, previous object delta, emitter hit): the WL130 FIX family through the object; '
                                     'complement NFIXO = coverage gap'},
        'seeds': 'common130b.seed_of: 1302000000 + base * 1e6 + crc32(key) % 997 * 1000 + k (cam 1, probe 2, qref 3, maps 4, '
                 'room 5, readout 6, test 7)',
        'criteria': A.RULES,
        'tolerance': A.TOL,
        'historical_inputs': {'wl123a_stage_b': str(CM.HIST_ROOT.relative_to(CM.REPO)), 'note': 'read only'},
        'not_done': ['training', 'tuning of networks / basis / state resolution / atom budget / receiver resolution', 'geometry change',
                     'sweeps', 'ROI optimisation', 'WL130A V5 / V6 / V8 reopening', 'BMW27', 'Integration Batch (WL132) change'],
        'development_record': [
            'Development passes used the training-light workloads S1 / L1 only (results/hist130b/dev/t1; never evidence).',
            'Workload rule: plan order (L129 / L130) replaced by the most-full-blocks rule because L129 has 0 full 8 x 8 blocks in '
            'through_focal (geometry / ROI counts only; no error value read).',
            'SC3 path-support stop: threshold 0.5 -> 0.05 after the development lens workload L1 showed matched coverage 0.22 (the '
            'NFIXO complement holds the ordinary room indirect light at the floor, which the brief asks to report as a coverage gap, '
            'not a stop); the 0.9 coverage condition of V5 SUPPORTED is unchanged.',
            'LensDomain enter / leave / inside evaluated in chunks of 131072 rays after a CUDA OOM on the 4.2 M-ray camera half '
            '(row-wise; identical results; T2 runs the chunked paths).',
            'T2 bounds-table tolerance rel 1e-12 -> 1e-9 (grazing-ray amplification of the batched product, measured 2.9e-10); hits '
            'and exits remain exact. T4: an unused 1 M-ray bounds call (3 GB) removed.',
            'JSON writer: numpy bool / int / float serialised as JSON types (were strings).',
            'Chain: VRAM guard (wait for no foreign python.exe and card <= 3000 MiB over three checks 10 s apart; per-step VRAM log) '
            'after a concurrent WL132 run pushed a development step into shared memory.',
            'Pre-freeze code review (subagent) fixes: chain tests.json check path (POSIX path inside python -c); wait_gpu maximum '
            'wait 6 h and numeric parsing; PDF rc capture and a 300 s Edge watchdog; lens R3 / R4 = lens-first M + room-first MO2 '
            '(the matched FIXO estimand counts every camera sample; MO2 was 0 inside the development ROI); coverage denominator = '
            'the loss-ROI class HIGH for both scenes (lens used c1 + c2); SC5 read from the maps / readout records against the '
            'stageT checkpoint sha256 (was hard-coded False); an SC4 stop on the sphere gives INCONCLUSIVE (NOT_TESTED kept for the '
            'lens); RoomStateTex shared by both halves disclosed (criteria.realisations); atomic maps save; imported repository '
            'modules hashed in imported_sha256 and enforced by the check.'],
        'code_sha256': code_hashes(),
        'imported_sha256': imported_hashes(),
    }


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'write':
        if CM.PROTOCOL.exists():
            sys.exit('protocol exists; frozen')
        CM.PROTOCOL.parent.mkdir(exist_ok=True)
        CM.PROTOCOL.write_text(json.dumps(build(), indent=1), encoding='utf-8', newline='\n')
        print('wrote', CM.PROTOCOL)
    elif cmd == 'check':
        p = json.loads(CM.PROTOCOL.read_text(encoding='utf-8'))
        frozen = {**p['code_sha256'], **p['imported_sha256']}; now = {**code_hashes(), **imported_hashes()}
        bad = {f: (frozen.get(f), now.get(f)) for f in set(frozen) | set(now) if frozen.get(f) != now.get(f)}
        print(json.dumps({'protocol': p['protocol'], 'mismatch': bad}, indent=1))
        sys.exit(1 if bad else 0)
