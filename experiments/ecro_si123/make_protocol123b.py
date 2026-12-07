"""WL123 Stage B protocol: writes protocol/si123b.json (Stage B design, candidate, arms, workloads, seeds, rules, code sha256) or checks
the code against it (append-only amendments).

usage: make_protocol123b.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CODE = ['tracer123b.py', 'jobs123b.py', 'test123b.py', 'analyze123b.py', 'chain123b.sh', 'make_protocol123b.py', 'protocol/planB_dev.json',
        'protocol/plan123.json']
STAGE_A = ['tracer123.py', 'jobs123.py', 'analyze123.py']                   # imported unchanged (frozen in Stage A)
SHARED = ['../ecro_d01b/tracer_b.py', '../ecro_d01/tracer_d01.py', '../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py',
          '../ecro_d01b/lens_b.py', '../ecro_d01b/analyzeD_b.py', '../ecro_d01b/stats_b.py', '../ecro_d01b/stageD_b.py']
PFILE = HERE / 'protocol' / 'si123b.json'
DEV_NOTES = HERE / 'protocol' / 'si123b_dev_notes.json'


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import tracer123b as T, jobs123b as J, analyze123b as A, test123b as TT
    return {
        'batch': 'WL123 ECRO source information preservation, Stage B (one compact source encoding; ideal utility, practical acquisition, '
                 'bounded EXC fitting), entered through the frozen Stage A outcome PROCEED_B (protocol si123.json, commit 9759f6cf)',
        'branch': 'ecro_dielectric', 'machine': 'local RTX 5080 (owner placement 2026-12-08)',
        'candidate': {
            'name': 'cd16 (direct sub-bin)',
            'definition': 'the object incident field keeps the ECRO encoding (level-1 object cell x 64 ECRO bins) for the reflected part '
                          'G_R; only the direct-source part G_S (next-event light, the part the ECRO source recipe acquires) is kept at '
                          '16 angular sub-bins (4 x 4 in z / azimuth) per ECRO bin; linear in the source; the object transport consumes '
                          'it through the existing EXC mechanism with input resolution m 16 for G_S (the minimal input-side adaptation) '
                          'and m 1 for G_R; the output (object sender table, room reads, readout) is unchanged',
            'why this one (decided after Stage A, before any Stage B evidence)': 'Stage A attributed the source-side loss on the gated '
                          'through-lens ROI to the angular sub-bin factor (c16 gain 0.152 vs spatial s1 0.008 at the same 16x state); '
                          'WL119B Stage C measured the same angular rung coarse_m16 as the best <= 16x first-object encoding (lens '
                          '0.169 / 0.173 vs coarse_m1 0.549); the direct part is what the existing source recipe acquires (its samples '
                          'are reused at m 16 without new rays), while the reflected part has no such acquisition in the candidate',
            'state': 'input state 17 / 2 = 8.5x the ECRO encoding; output state unchanged'},
        'arms': {'B (existing)': 'input c1 (ECRO encoding), oracle or practical', 'O (oracles)': 'X exact incident field; c16 (both parts at '
                 'm 16)', 'C (candidate)': 'cd16 oracle, pd16 practical (fitted: EXC_A)'},
        'outputs': A.OUTMAP, 'tracer (docstring)': T.__doc__, 'jobs (docstring)': J.__doc__, 'analysis (docstring)': A.__doc__,
        'probe variants (S128 / O128)': {'S128': [list(map(str, v)) for v in J.variants('S128')],
                                         'O128': [list(map(str, v)) for v in J.variants('O128')]},
        'probe K': J.K_PROBE, 'source recipe (points, light samples)': [J.SRC_NPTS, J.SRC_NLS], 'EXC samples per output slot': J.EXC_SAMPLES,
        'sender re-draw tries': T.TRIES_SND,
        'workloads': 'the Stage A plan unchanged (protocol/plan123.json: S 16 x ZC / V0, O 8 x V0, L 25 (VTLL 20 lights, V0 16)); both '
                     'camera seeds per view; new camera / probe seeds (bases 62 / 63); the Stage A oracle incident tables reused (replica k '
                     'with camera seed k)',
        'gated ROIs': A.GATED, 'control ROIs': A.CONTROL, 'descriptive ROIs': A.DESCR, 'rules': A.RULES,
        'tests': TT.__doc__,
        'disclosures': [
            'the candidate form, the out_dom share 0.5 and the outcome order were fixed after the Stage A results were known; with the '
            'Stage A output arm (no sender table) the through-lens focal ROI would already meet out_dom (e_out 0.414 >= 0.5 x 0.611); '
            'Stage B measures the output chain with the sender table, which Stage A did not',
            'the Stage B workloads are the Stage A held-out workloads (same lights and views, new camera / probe seeds); the Stage A '
            'oracle tables are reused; only the cd16 / practical / sender / fitted arms are new',
            'practical acquisition is exercised for G_S only; G_R is the oracle c1 table in every practical arm (identical across B and C)',
            'the sender table acts at the first entry of a class-1 probe walk into the object; with the exact input (X) later re-entries '
            'stay exact (with tables the lane ends at the first exit, so there is one entry)',
            'the fitted arm is the existing EXC operator estimated from one finite chain realisation (WL119B budget); no learned generator '
            'is trained (the brief excludes full-scale generator training): learned-generator dynamics remain unverified'],
        'existing evidence reused (not re-measured)': {
            'WL119B Stage C encoding ladder': 'coarse_m16 sphere 0.235 / 0.268, lens 0.169 / 0.173; coarse_m1 0.447 / 0.462, 0.549 / 0.550; '
                                              'spr_m16 0.075 (sphere), 0.128 (lens)',
            'WL120': 'binned glass sender F1_8 0.49 / 0.67 (patch / bin)'},
        'development (dev seeds, training lights 0 / 1, before the freeze)': json.loads(DEV_NOTES.read_text()) if DEV_NOTES.exists() else None,
        'code_sha256': {p: sha(p) for p in CODE + STAGE_A + SHARED + (['protocol/si123b_dev_notes.json'] if DEV_NOTES.exists() else [])},
        'amendments': []}


def main():
    cmd = sys.argv[1]
    if cmd == 'write':
        if PFILE.exists():
            raise SystemExit('protocol exists (append-only: use amend)')
        PFILE.write_text(json.dumps(protocol(), indent=1, default=str))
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
        PFILE.write_text(json.dumps(P, indent=1, default=str))
        print('amended', sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
