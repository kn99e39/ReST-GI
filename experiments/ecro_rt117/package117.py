"""WL117 reviewer package: sha256 manifest of the raw results and figures, copies of the key JSONs, index.html.
  python package117.py RESULTS_ROOT EVAL_DIR          (results/ecro_rt117, evaluation/117)
"""
import hashlib, html, json, sys
from pathlib import Path

R = Path(sys.argv[1]); E = Path(sys.argv[2]); EXP = Path(__file__).resolve().parent


def h(p):
    d = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            d.update(b)
    return d.hexdigest()


copies = {'local/analysis117.json': 'wl117_analysis_aggregate.json', 'local/figdata/figdata117.json': 'wl117_figure_run_and_contention_burst_test.json',
          'local/figdata/contention_artefact_full.json': 'wl117_contention_check_artefact_full_recompute.json',
          'local/dev/prof117_lr3.json': 'wl117_LR3_instrumented_profile_local.json', 'local/deployed_hashes_local.txt': 'wl117_local_deployed_input_hashes.txt'}
for src, dst in copies.items():
    if (R / src).exists():
        (E / dst).write_bytes((R / src).read_bytes())
for p in ('protocol/wl117.json', 'protocol/wl117_amendment1.json'):
    (E / Path(p).name).write_bytes((EXP / p).read_bytes())
raw = {p.relative_to(R).as_posix(): h(p) for p in sorted(R.rglob('*')) if p.is_file()}
figs = json.loads((E / 'figures.json').read_text())['figures']
CAP = {
    'wl117_01': 'Before / after latency. LR3 (F2, primary): B1 reference -> B2 common runtime -> B3 (+ gen117). scene86 (F1): WL101 arms re-measured on the 5080 vs B3; red crosses = B0 historical 3090. F3: generator + table assembly + frame, reference vs optimised.',
    'wl117_02': 'Generator substages (CUDA events, instrumented, separate from timing): directional c/a heads dominate LR3 before and after; dense 4x4 and CAR-16 heads dominate F3.',
    'wl117_03': 'Optimisation attribution with measured effects and classes A-D.',
    'wl117_04': 'Generator and frame scaling over the scene86 synthetic patch refinements (quality not qualified at s != 1) and the LR3 real scene; log-log exponents.',
    'wl117_05': 'Memory vs N (torch allocator) with dense / CSR Ft reference sizes; LR3 resident state.',
    'wl117_06': 'Measured relation sparsity (Ft nonzeros, density, LR3 row-nnz statistics).',
    'wl117_07': 'Lifecycle costs: static frame, source update, geometry update (LR3 has no geometry edit: full recompute is a cost diagnostic).',
    'wl117_08': 'Same-checkpoint full relation rebuild vs selective (dirty re-trace) update on the four WL101 workloads.',
    'wl117_09': 'Quality-preservation matrix: LR3 T1-T8 for three checkpoints on both machines, F1 / F3 equivalence; red cells are cross-GPU reference comparisons.',
    'wl117_10': 'Matched renders (same checkpoint, same seed, same frame program).',
    'wl117_11': 'Absolute error maps on one shared scale (linear and log rows).',
    'wl117_12': 'Failure and rejected-optimisation record.'}
man = {'batch': 'WL117 - ECRO Runtime Optimization and Architectural Cost Attribution (regular numbered batch)',
       'worklog': 'docs/worklogs/117_WORKLOG_ECRO_RUNTIME_OPTIMIZATION_AND_COST_ATTRIBUTION.md',
       'protocol': 'experiments/ecro_rt117/protocol/wl117.json (freeze 9fdf63cd) + wl117_amendment1.json (local RTX 5080, before primary)',
       'commits': ['9fdf63cd', 'b4162c63', 'e442c83f', 'f52ca273', '3f2ede3e', '5b517497', 'bb8868c5', '5fc457f2'],
       'deployed_snapshot_primary': (R / 'local' / 'prim' / 'chain.log').read_text().split('commit ')[1].split()[0] if (R / 'local' / 'prim' / 'chain.log').exists() else None,
       'primary_machine': 'local PC: RTX 5080 16 GB (driver 610.88, WDDM, display GPU), Ryzen 9 9950X3D, Windows 11; Mitsuba 3.9.1 / Dr.Jit 1.5.0, torch 2.8.0+cu128, triton-windows 3.4.0',
       'development_machine': 'LabServer69 RTX 3090 (shared, development evidence only): Mitsuba 3.8.0 / Dr.Jit 1.3.1, torch 2.3.1',
       'historical_B0': 'results/ecro_dyn101/evidence69 (WL101, LabServer69 RTX 3090)',
       'raw_root': R.as_posix(), 'raw_sha256': raw, 'copied': copies,
       'figures': [{'file': f, 'sha256': h(E / f), 'caption': CAP.get(f[:8], '')} for f in figs],
       'report_tables': {'file': 'report117.json', 'sha256': h(E / 'report117.json')}}
(E / 'manifest.json').write_text(json.dumps(man, indent=1))
rows = ''.join(f'<figure><img src="{html.escape(f["file"])}" loading="lazy"><figcaption><b>{html.escape(f["file"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>'
               for f in man['figures'])
(E / 'index.html').write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL117 Runtime Optimization</title><style>body{{font-family:system-ui,sans-serif;max-width:1500px;margin:auto;padding:16px;background:#fff;color:#111}}
img{{max-width:100%;border:1px solid #ccc}}figure{{margin:24px 0}}figcaption{{font-size:14px;color:#333}}</style></head><body>
<h1>WL117 - ECRO runtime optimization and architectural cost attribution</h1>
<p>Worklog: {html.escape(man['worklog'])}. Primary machine: {html.escape(man['primary_machine'])}. Raw results and hashes: manifest.json.
Tables: report117.json. Protocol: wl117.json + wl117_amendment1.json.</p>{rows}</body></html>""", encoding='utf-8')
print('manifest', len(raw), 'raw files,', len(figs), 'figures')
