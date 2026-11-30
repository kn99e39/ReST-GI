"""WL116A reviewer package -> evaluation/116A (copies of the decision / precision / test / post hoc JSONs, sha256 of every raw file under
results/ecro_sa116a/primary, figure list, index.html). Run from the repository root after posthocA116a.py.

  python experiments/ecro_sa116/package116a.py
"""
import json, hashlib, shutil, html
from pathlib import Path

R = Path('results/ecro_sa116a'); P = R / 'primary'; E = Path('evaluation/116A')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


copies = {P / 'analysis/precision_n256.json': 'stageA1_pilot_precision_n256.json',
          P / 'analysis/precision_n1024.json': 'stageA1_pilot_precision_n1024_frozen_stop.json',
          P / 'analysis/posthoc_pilot_gate_by_N.json': 'posthoc_pilot_views_original_gate_and_precision_by_N64_N256_N1024.json',
          P / 'tests/tests116a_n256.json': 'tests116a_accumulation_n256.json', P / 'tests/tests116a_n1024.json': 'tests116a_accumulation_n1024.json',
          P / 'status.txt': 'chain116a_status.txt', R / 'a1_existing_capture_views.json': 'stageA1_planning_from_WL116_capture_views.json'}
out = []
for s, d in copies.items():
    shutil.copyfile(s, E / d); out.append({'file': d, 'from': s.as_posix(), 'sha256': sha(E / d)})
raw = {p.relative_to(P).as_posix(): sha(p) for p in sorted(P.rglob('*')) if p.is_file()}
figs = json.loads((E / 'figures_manifest.json').read_text())
man = {'batch': 'WL116A (suffix batch of WL116)', 'machine': 'local RTX 5080 16 GB (driver 610.88), Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.7.1 (external/8dna26/.venv-cu128)',
       'protocol_commit': 'ab314f85', 'execution_fix_commits': ['a045d2b0', '2cac877c'], 'raw_root': P.as_posix(), 'raw_sha256': raw,
       'review_copies': out, 'figures': [dict(f, sha256=sha(E / f['file'])) for f in figs['figures']],
       'residual_scale_max_abs_luminance': figs.get('residual_scale_max_abs_luminance'),
       'note': 'Stage A1 only: the frozen budget rule stopped the batch at N = 1,024 (A_PRECISION_UNRESOLVED; P2 of J16_8 at F3_W0 = 0.519 % vs 0.5 %). '
               'A2 / A3 and the continuation (WL116 Stages B-H) were not run. posthoc_* is post hoc and descriptive (four pilot views, not the SELECTION decision). '
               'N = 64 rows use the WL116 vislab70 streams (results/ecro_sa116/vislab70, hashed in evaluation/116/manifest.json).'}
(E / 'manifest.json').write_text(json.dumps(man, indent=1))
rows = '\n'.join('<figure><img src="%s" alt="%s"><figcaption><b>%s</b><br>%s</figcaption></figure>' % (html.escape(f['file']), html.escape(f['file']), html.escape(f['file']), html.escape(f['caption'])) for f in figs['figures'])
links = ' | '.join('<a href="%s">%s</a>' % (c['file'], c['file']) for c in out)
(E / 'index.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WL116A figures</title>'
    '<style>body{font-family:system-ui,sans-serif;margin:16px;background:#fff;color:#222;max-width:1500px}figure{margin:0 0 32px}img{max-width:100%;height:auto;border:1px solid #ddd}figcaption{font-size:14px;margin-top:6px}</style></head>'
    '<body><h1>WL116A: oracle precision qualification for the WL116 joint table (stopped at Stage A1)</h1><p>Worklog: docs/worklogs/116A_WORKLOG_JOINT_TABLE_ORACLE_PRECISION_QUALIFICATION.md. Result files: '
    + links + '</p>' + rows + '</body></html>', encoding='utf-8')
print(len(raw), 'raw files;', len(out), 'copies;', len(figs['figures']), 'figures')
