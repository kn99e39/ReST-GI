"""Build evaluation/132A/index.html and index.pdf from the figures and JSON files already in that folder, and record their hashes in
manifest.json. Presentation only: no number is computed here. Usage: python package132a.py"""
import hashlib, json, subprocess, tempfile, time
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / 'evaluation' / '132A'
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
CSS = '''body{font-family:"Segoe UI",system-ui,sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;color:#191919;line-height:1.45}
h1{font-size:21px} h2{font-size:16px;margin-top:22px} table{border-collapse:collapse;font-size:13px;margin:8px 0 14px}
td,th{border:1px solid #ccc;padding:4px 9px;text-align:left;vertical-align:top} th{background:#f3f3f3}
.box{background:#f6f6f6;padding:8px 12px;margin:10px 0} figure{margin:0 0 32px;break-inside:avoid} img{display:block;max-width:100%;height:auto}
.pair{display:flex;gap:10px;margin-top:8px} .pair div{flex:1;min-width:0;font-size:13px} figcaption{font-size:13px;margin-top:6px}
@page{size:A4 landscape;margin:10mm}
@media print{body{max-width:none;margin:0;padding:0;font-size:13px;line-height:1.35} h2{margin:12px 0 4px} table{font-size:12px;margin:4px 0 8px} td,th{padding:2px 8px} figure{break-before:page;margin:0} img.grid{max-height:165mm;width:auto;margin:0 auto}}'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def page(man, tr):
    val = {v['step']: v for v in tr['val']}; steps = sorted(val)
    row = lambda name, key: f'<tr><td>{name}</td>' + ''.join(f'<td>{val[s][key]:.3f}</td>' for s in steps) + '</tr>'
    cams = [man[f'camera_{i}'] for i in range(1, 7)]
    ct = ''.join(f'<tr><td>{c["camera"]}{" (headlight)" if c["camera"] == 5 else ""}</td><td>{100 * c["learned_light_share_of_reference"]:.1f} %</td>'
                 f'<td>{100 * c["learned_light_h2_over_reference"]:.1f} %</td><td>{c["ldr_rmse_full"]:.3f}</td></tr>' for c in cams)
    figs = ('<figure><img class="grid" src="all_cameras_comparison.png" alt="All six cameras"><figcaption><b>All cameras.</b> '
            'Reference, H2, absolute error, and the light from bounce 3 on for both.</figcaption></figure>')
    for i in range(1, 7):
        extra = ' Parts of the headlight reflector that are bright in the reference are black in the H2 frame.' if i == 5 else ''
        figs += (f'<figure><img src="camera_{i}_comparison.png" alt="Camera {i} comparison"><div class="pair"><div>Reference, 4,096 spp'
                 f'<img src="camera_{i}_reference.png" alt="Camera {i} reference"></div><div>H2, 1,024 spp<img src="camera_{i}_h2.png" alt="Camera {i} H2">'
                 f'</div></div><figcaption><b>Camera {i}.</b> Top: comparison strip. Bottom: the two full images, larger.{extra}</figcaption></figure>')
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>132A: BMW27 with glass, H2 preview</title><style>
{CSS}</style></head><body><h1>132A: BMW27 with glass, H2 preview run</h1>
<div class="box"><b>The training failed.</b> The output fell below 5 % of the target at step 76 and did not recover; the run stopped at step
{tr["last_step"]:,} of {tr["steps"]:,}. The full images still look close to the reference, but <b>this is not evidence of learning</b>: emission and
bounces 1 and 2 are ray traced, and only the light from bounce 3 on comes from the model. This is a preview run without a verdict.</div>
<h2>Validation (8 items)</h2>
<table><tr><th></th>{"".join(f"<th>Step {s:,}</th>" for s in steps)}</tr>{row("Relative L1 error (a model that predicts zero has 1.0)", "whole_rel_l1")}{row("Predicted / target light", "pred_over_target")}</table>
<h2>Rendered images</h2>
<table><tr><th>Camera</th><th>Learned part (bounce 3 on), share of the reference image</th><th>H2 amount / reference amount</th><th>Display RMSE, full image</th></tr>{ct}</table>
<h2>How to read the figures</h2>
<ul><li>Error maps share one absolute scale, 0 to 0.25 display units.</li><li>The light from bounce 3 on is shown 8 times brighter.</li>
<li>The speckle on the car paint also appears in the reference. It is probably sampling noise of the ray-traced part, and it contributes to the display RMSE.</li>
<li>Glass is modelled as thin sheets that mirror or pass light straight on, without refraction, in both the H2 frames and the reference.</li></ul>
<p>Seed {tr["seed"]}. Details and limits: docs/worklogs/132A_WORKLOG_BMW27_GLASS_H2_PREVIEW.md.</p>
{figs}</body></html>'''


def main():
    mp = OUT / 'manifest.json'; man = json.loads(mp.read_text(encoding='utf-8')); tr = json.loads((OUT / 'training_summary.json').read_text(encoding='utf-8'))
    html, pdf = OUT / 'index.html', OUT / 'index.pdf'
    html.write_text(page(man, tr), encoding='utf-8', newline='\n'); pdf.unlink(missing_ok=True)
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={tempfile.mkdtemp(prefix="edge132a_")}',
                    f'--print-to-pdf={pdf}', html.as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last, same = -1, 0
    for _ in range(120):
        time.sleep(1); size = pdf.stat().st_size if pdf.exists() else -1
        same = same + 1 if size == last and size > 0 else 0; last = size
        if same >= 3: break
    else:
        raise SystemExit('PDF not written')
    man.update(index_html_sha256=sha(html), index_pdf_sha256=sha(pdf), package_script_sha256=sha(__file__))
    mp.write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n'); print(pdf, last)


if __name__ == '__main__':
    main()
