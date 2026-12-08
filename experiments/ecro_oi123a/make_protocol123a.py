"""WL123A Stage A protocol: writes protocol/oi123a.json (Stage A design, arms, workloads, seeds, rules, code sha256) or checks the code
against it (append-only amendments).

usage: make_protocol123a.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CODE = ['tracer123a.py', 'jobs123a.py', 'test123a.py', 'analyze123a.py', 'chain123a.sh', 'make_protocol123a.py', 'protocol/planA.json',
        'protocol/planA_dev.json']
WL123 = ['../ecro_si123/tracer123.py', '../ecro_si123/tracer123b.py', '../ecro_si123/jobs123.py', '../ecro_si123/analyze123.py']
SHARED = ['../ecro_d01b/tracer_b.py', '../ecro_d01/tracer_d01.py', '../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py',
          '../ecro_d01b/lens_b.py', '../ecro_d01b/analyzeD_b.py', '../ecro_d01b/stats_b.py', '../ecro_d01b/stageD_b.py']
PFILE = HERE / 'protocol' / 'oi123a.json'
DEV_NOTES = HERE / 'protocol' / 'oi123a_dev_notes.json'


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import tracer123a as T, jobs123a as J, analyze123a as A, test123a as TT
    return {
        'batch': 'WL123A ECRO output information preservation (suffix batch of WL123), Stage A: attribution of the ECRO output-chain loss '
                 'with the exact source and exact local transport (internal gate to Stage B)',
        'branch': 'ecro_dielectric (worktree d01)', 'machine': 'local RTX 5080 (owner placement 2026-12-08)',
        'question': 'which elements of the existing ECRO output chain (glass sender spatial / angular / joint discretisation, stationary '
                    'room readout discretisation, their interaction) carry the WL123 output loss, and does any tested uniform finite '
                    'refinement of the existing output tables reach the HIGH tolerance with the exact source',
        'design': {
            'source': 'exact incident field everywhere (no source table); exact local transport (walks of the WL119B / WL123 probes)',
            'output tables': 'oracle tables realised as probe averages (tracer_b / tracer123b probes): the room read of a class-1 probe at '
                             'a uniform point of its L x L sub-cell, and the object outgoing (sender) table at (level l, m sub-bins) read '
                             'at the camera read (class 2) or re-drawn at the first entry of a class-1 probe walk into the object',
            'factorial': 'class 2: every sender spec; class 1: readout {pt, R1, R2, R4, R8} x sender {x, SA1m1} for every workload, the '
                         'sender ladder at the exact readout and selected (R8 / R4, sender) combinations; the full class-1 sender ladder '
                         'on the gated through-lens view (L VTLL), a subset elsewhere (jobs docstring)',
            'common random numbers': 'every arm of a read uses the same candidate / walk / re-draw streams (tracer123b), so paired '
                                     'differences have low variance'},
        'tracer (docstring)': T.__doc__, 'jobs (docstring)': J.__doc__, 'analysis (docstring)': A.__doc__, 'tests': TT.__doc__,
        'probe variants': {k: [[v[0], v[1], list(v[2]), list(v[3]) if v[3] else None] for v in J.variants(*k.split('_'))]
                           for k in ('S128_ZC', 'S128_V0', 'O128_V0', 'L129_VTLL', 'L128_V0')},
        'probe K': J.K_PROBE, 'sender re-draw tries': T.TRIES_SND,
        'workloads': 'the WL123 held-out plan unchanged (protocol/planA.json = WL123 plan123.json: S 16 lights x ZC / V0, O 8 x V0, L 25 '
                     '(VTLL 20 lights, V0 16)); two camera seeds per view; new camera / probe seeds (bases 72 / 73; WL123 used 52 / 53 and '
                     '62 / 63). The confirmation set (sphere S144-S159, the moved lens) is not used in Stage A',
        'gated ROIs': A.GATED, 'control ROIs': A.CONTROL, 'descriptive ROIs': A.DESCR, 'rules': A.RULES, 'diffs': A.DIFFS,
        'disclosures': [
            'the Stage A workloads are the WL123 held-out workloads (exposed in WL123); only the output arms beyond (R1, x) / (R1, SA1m1) and '
            'the camera / probe seeds are new',
            'the sphere class-2 sender ladder on the floor caustic replicates WL119B Stage D (S_VCS: S / A / SA ladders) on held-out lights; '
            'it is needed here on the same streams as the class-1 arms to form HIGH combinations',
            'the through-lens readout ladder with the exact sender replicates WL120 (LZ_VTL fixture light) on held-out lights; new are its '
            'interaction with the sender ladder and the sender ladder itself on the through-lens class-1 path',
            'the probes realise ideal (infinitely sampled) uniform tables; finite-chain table estimation (EXC), practical acquisition and '
            'selective layouts are Stage B / D questions',
            'a sender re-draw acts at the first entry of a class-1 probe walk into the object; later re-entries stay exact (WL123)'],
        'existing evidence reused (not re-measured as new)': {
            'WL119B class-2 sphere floor caustic (S_VCS)': 'coarse_m1 0.487, coarse_m16 0.473, spr_m1 0.296, spr_m16 0.188, f8_m4 0.147; '
                                                           'S coarse / spr / f8 0.471 / 0.171 / 0.066; A m1 / m4 / m16 0.224 / 0.106 / 0.040',
            'WL120 OCQ room ladder': 'class-2 floor caustic S1 / S2 / S4 / S8 0.0991 / 0.0254 / 0.0076 / 0.0028; through-lens class-1 LZ_VTL '
                                     'S1 0.434, S4 0.0995, S8 0.0302 with the exact sender'},
        'development (dev seeds, training lights, before the freeze)': json.loads(DEV_NOTES.read_text()) if DEV_NOTES.exists() else None,
        'code_sha256': {p: sha(p) for p in CODE + WL123 + SHARED + (['protocol/oi123a_dev_notes.json'] if DEV_NOTES.exists() else [])},
        'amendments': []}


def main():
    cmd = sys.argv[1]
    if cmd == 'write':
        if PFILE.exists():
            raise SystemExit('protocol exists (append-only: use amend)')
        PFILE.write_text(json.dumps(protocol(), indent=1, default=str), newline='\n')
        print('written', PFILE)
    elif cmd == 'check':
        P = json.loads(PFILE.read_text())
        bad = [p for p, h in P['code_sha256'].items() if sha(p) != h]
        for a in P['amendments']:
            for p, h in a.get('code_sha256', {}).items():
                if sha(p) == h and p in bad:
                    bad.remove(p)
        print('mismatch', bad)
        sys.exit(1 if bad else 0)
    elif cmd == 'amend':
        P = json.loads(PFILE.read_text())
        P['amendments'].append({'n': int(sys.argv[2]), 'text': sys.argv[3], 'code_sha256': {p: sha(p) for p in P['code_sha256']}})
        PFILE.write_text(json.dumps(P, indent=1, default=str), newline='\n')
        print('amended', sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
