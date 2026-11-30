import json, hashlib, shutil, html
from pathlib import Path
R = Path('results/ecro_sa116/vislab70'); E = Path('evaluation/116')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
copies = {'analysis/stageA_decision.json': 'stageA_decision.json', 'analysis/stageA_metrics.json': 'stageA_metrics_per_view_and_arm.json',
          'analysis/stageA_queries.json': 'stageA_event2_query_distribution.json', 'analysis/posthoc_stageA_table_noise.json': 'posthoc_stageA_table_noise.json',
          'cross_machine_conJ_check.json': 'cross_machine_joint_construction_check.json', 'tests/tests116_A.json': 'tests116_A_server.json', 'status.txt': 'chain_status_vislab70.txt'}
out = []
for s, d in copies.items():
    shutil.copyfile(R / s, E / d); out.append({'file': d, 'from': 'results/ecro_sa116/vislab70/' + s, 'sha256': sha(E / d)})
s, d = 'results/ecro_sa116/dev/tests/tests116_D.json', 'tests116_D_dev_forced_rung.json'
shutil.copyfile(s, E / d); out.append({'file': d, 'from': s, 'sha256': sha(E / d)})
raw = {p.relative_to(R).as_posix(): sha(p) for p in sorted(R.rglob('*')) if p.is_file()}
figs = json.loads((E / 'figures_manifest.json').read_text())
man = {'batch': 'WL116', 'machine': 'vislab70 RTX 3090 (GPU 0) for the evidence run; local RTX 5080 for development, the partial first run and analysis/figures',
       'protocol_commit': '58bef2cb', 'evidence_code_commit': '351bd7d8', 'raw_root': 'results/ecro_sa116/vislab70', 'raw_sha256': raw,
       'review_copies': out, 'figures': [dict(f, sha256=sha(E / f['file'])) for f in figs['figures']], 'skipped_figures': figs['skipped'],
       'note': 'Stage A only: the frozen Stage A decision stopped the batch (STAGE_A_NOT_ADEQUATE); Stages B-H were not run. posthoc_* is post hoc and descriptive. The joint constructions (30 GB) and captures (5 GB) remain on vislab70 (~/rest_sa116/repo/results/ecro_sa116/primary); the constructions are also bit-identical locally in results/ecro_sa116/primary.'}
(E / 'manifest.json').write_text(json.dumps(man, indent=1))
rows = '\n'.join('<figure><img src="%s" alt="%s"><figcaption><b>%s</b><br>%s</figcaption></figure>' % (html.escape(f['file']), html.escape(f['file']), html.escape(f['file']), html.escape(f['caption'])) for f in figs['figures'])
links = ' | '.join('<a href="%s">%s</a>' % (c['file'], c['file']) for c in out)
(E / 'index.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WL116 figures</title>'
    '<style>body{font-family:system-ui,sans-serif;margin:16px;background:#fff;color:#222;max-width:1500px}figure{margin:0 0 32px}img{max-width:100%;height:auto;border:1px solid #ddd}figcaption{font-size:14px;margin-top:6px}</style></head>'
    '<body><h1>WL116: compact spatio-angular HIGH representation (stopped at Stage A)</h1><p>Worklog: docs/worklogs/116_WORKLOG_COMPACT_SPATIO_ANGULAR_HIGH_REPRESENTATION.md. Result files: ' + links + '</p>' + rows + '</body></html>')
print(len(raw), 'raw files;', len(out), 'copies;', len(figs['figures']), 'figures')
