"""Build and verify the 512-pixel WL138 readout from original-path evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic, sleep, time_ns

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results/coflo138/primary"
OUT = ROOT / "evaluation/138"
QA = RAW.parent / "qa"
HEADS = ("WL138 · Existing CoFLO opaque response", "Point and area illumination",
         "Rough, near-delta and ideal mirror response")


def record(name):
    return json.loads((RAW / f"{name}.json").read_text(encoding="utf-8"))


def table(headers, rows):
    html = "<table><thead><tr>" + "".join(f"<th>{x}</th>" for x in headers) + "</tr></thead><tbody>"
    return html + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table>"


def montage(cases, name):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    size, gap, head, label = 512, 18, 58, 225
    preview = Image.new("RGB", (label + len(cases) * (size+gap), head + 2 * (size+gap)), "white")
    d = ImageDraw.Draw(preview)
    font = ImageFont.truetype("segoeui.ttf", 31)
    for j, arm in enumerate(("Original walk", "Tagged MIS")):
        d.text((label-10, head+size//2+j*(size+gap)), arm, fill="#153745", font=font, anchor="rm")
    for i, (file, title) in enumerate(cases):
        x = label+i*(size+gap)
        d.text((x+size//2, head//2), title, fill="#153745", font=font, anchor="mm")
        with np.load(RAW / f"{file}.npz") as z:
            direct_emitter = z["reference"][..., int(z["emit"]), :]
            frames = (z["native"][..., 3, :] + direct_emitter,
                      z["reference"][..., int(z["room"]), :] + direct_emitter)
        for j, v in enumerate(frames):
            assert v.shape == (size, size, 3)
            s = np.maximum(v, 0) / .4
            tone = (s/(1+s))**(1/2.2)
            preview.paste(Image.fromarray(np.rint(tone*255).astype(np.uint8)), (x, head+j*(size+gap)))
    preview.save(OUT / (name + ".png"))


def section(head, body):
    return f"<section><h2>{head}</h2>{body}</section>"


def rendered_image(name, caption):
    return (f"<figure><a href='{name}.png'><img src='{name}.png' alt='{caption}'></a>"
            f"<figcaption>{caption}</figcaption></figure>")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    first = (("point_diffuse", "Point"), ("sphere_diffuse", "Sphere"),
             ("rect_small_diffuse", "Small rectangle"), ("rect_large_diffuse", "Large rectangle"),
             ("rect_tilt_diffuse", "Tilted rectangle"))
    second = (("rect_large_diffuse", "Diffuse"), ("rect_large_rough", "GGX α 0.24"),
              ("rect_large_sharp_q128", "GGX α 0.025"), ("rect_large_mirror_q128", "Ideal mirror"))
    montage(first, "lights")
    montage(second, "materials")
    files = [p.stem for p in sorted(RAW.glob("*.json"))]
    for f in files:
        shutil.copyfile(RAW / (f + ".json"), OUT / (f + ".json"))
    fa, ga = record("stock_floor"), record("stock_e2p")
    dy = record("stock_light_scale")
    rows = []
    for rec, split, kind, name in ((fa, "BEAMD/held_member", "all", "Diffuse one-flight"),
                                    (ga, "BEAM/held_member", "directional", "Glossy to directional action"),
                                    (ga, "BEAM/held_member", "narrow", "Glossy to narrow action"),
                                    (ga, "LIGHT/held", "all", "Held point-light transport")):
        vals = [c["composed_from_wrapped_chain"][split][kind]["recomputed"]
                for k, c in rec["checkpoints"].items() if "__FF__" in k]
        assert rec["summary"]["all_params_unchanged"]
        rows.append((name, split, " / ".join(f"{x:.3f}" for x in vals)))
    page0 = section(HEADS[0],
                    "<p class='lead'>The original OpaqueK checkpoints run on their original diffuse and glossy cohorts. "
                    "The learned chain delivers one coupled flight and terminal response probes. The room renders on the following pages use the original physical walker.</p>"
                    + table(("Frozen learned response", "Original held workload", "Relative L1, two seeds"), rows)
                    + "<p>OpaqueK retains joint spatial and within-bin angular irradiance moments, outputs local functional radiance, "
                    "evaluates it on the original geometry hit bank, and passes the projected result to the terminal response. "
                    "At E2, the incident tensor has 490 spatial and 576 angular source nodes. After flight, 16 receivers each carry 28,224 incident projections and return 21 probe values. "
                    "A terminal probe output cannot feed the next material response as an outgoing field.</p>"
                    + f"<p>On one held point light an RGB intensity edit with frozen weights gives {dy['updated_vs_physical']:.3f} relative L2 against the correspondingly scaled independent physical target. "
                    f"Stale transport gives {dy['stale_vs_physical']:.3f}. The output linearity check is {dy['outgoing_homogeneity']:.2e}. "
                    "The check keeps the emitter position and geometry fixed.</p>"
                    + "<p>All original loaded parameter hashes match. Scene-level learned area lighting, ideal mirrors, textured interreflection and rigid edits remain unqualified. "
                    "The fixed baseline experiment starts at WL130B close-out fbfe0e78 and uses original dependencies.</p>")

    def stats(cases):
        rows = []
        for item, title in cases:
            r = record(item)
            v = r["metrics"]["room"]
            rows.append((title, r.get("spp_per_half", 16), f'{v["energy_ratio"]:.3f}', f'{v["debiased_rel_l2"]:.3f}',
                         f'{v["ref_split_mean_noise"]:.3f}', f'{r["native_indirect_share"]:.1%}'))
        return table(("Case", "spp/half", "Energy/MIS", "Corrected L2", "Ref. noise", "Original indirect share"), rows)

    page1 = section(HEADS[1], rendered_image("lights", "Actual 512 × 512 physical-room renders. Both rows include the same saved primary-emitter layer for display. The numerical comparisons retain the room-only estimand.")
                    + stats(first)
                    + "<p>All fixtures share total emitted RGB power and the original room. The two rectangles differ in extent, and the last rotates the large rectangle by 30°. "
                    "The area result qualifies the existing physical source sampler on these cases. It gives no learned emitter claim.</p>")
    page2 = section(HEADS[2], rendered_image("materials", "Diffuse, GGX rough floor, GGX near-delta floor, and ideal mirror. Both rows include the same primary-emitter layer. Reflected emitter transport remains part of the room calculation.")
                    + stats(second)
                    + "<p>The original walker samples direct light only at non-delta vertices and discards emitter-hit radiance in its room term. "
                    "Tagged MIS includes a light reached after an ideal reflection. This explains the missing reflected source region. "
                    "The GGX case evaluates finite-width lobes. The sharp and mirror rows repeat the same two streams at 128 spp per half.</p>"
                    + "<p>Evidence " + " · ".join(f"<a href='{k}.json'>{k}</a>" for k in ("stock_floor", "stock_e2p", "stock_light_scale", "rect_large_sharp_q128", "rect_large_mirror_q128")) + "</p>")
    style = """*{box-sizing:border-box}body{margin:20px auto;padding:0 18px;max-width:1200px;color:#153745;font:14px/1.38 system-ui}section{border-top:2px solid #247b70;padding:8px 0 16px}h2{margin:7px 0 10px;font-size:25px}p{margin:8px 0}.lead{font-size:16px}table{width:100%;border-collapse:collapse;margin:7px 0;font-size:12px}th,td{text-align:left;border-bottom:1px solid #ccdfdf;padding:4px 7px}th{background:#eaf4f2}figure{margin:4px 0 7px}img{width:100%;max-height:91mm;object-fit:contain;display:block}figcaption{color:#4a626b;font-size:11.5px}
@page{size:A4 landscape;margin:10mm 13mm 11mm;@bottom-left{content:'WL138 · Original CoFLO paths';font:8pt system-ui;color:#496575}@bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#496575}}
@media print{html{print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}section{break-before:page}section:first-child{break-before:auto}tr,figure{break-inside:avoid}}"""
    (OUT / "index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>WL138 · CoFLO</title><style>"
                                    + style + "</style><body>" + page0 + page1 + page2 + "</body></html>", encoding="utf-8")


def print_pdf():
    import pypdfium2 as pdf
    from PIL import Image, ImageOps
    QA.mkdir(parents=True, exist_ok=True)
    tag = time_ns()
    p = QA / f"review-{tag}.pdf"
    edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
    subprocess.Popen([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                      f"--user-data-dir={QA / str(tag)}", f"--print-to-pdf={p}", (OUT / "index.html").as_uri()],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    end = monotonic() + 45
    while monotonic() < end:
        if p.is_file() and p.read_bytes().rstrip().endswith(b"%%EOF"):
            break
        sleep(.25)
    else:
        raise RuntimeError("Edge did not finish the PDF")
    doc = pdf.PdfDocument(p)
    assert len(doc) == len(HEADS), len(doc)
    sheet = Image.new("RGB", (1180, 830), "#e0eceb")
    for i, h in enumerate(HEADS):
        page = doc[i]
        txt = page.get_textpage().get_text_bounded()
        assert h in txt and f"{i+1} / {len(HEADS)}" in txt, txt[:300]
        img = page.render(scale=1.45).to_pil().convert("RGB")
        img.save(QA / f"page-{i+1}.png")
        sheet.paste(ImageOps.contain(img, (570, 400)), (10+i%2*590, 10+i//2*415))
    doc.close()
    sheet.save(QA / "review.png")
    shutil.copyfile(p, OUT / "index.pdf")
    files = {path.name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
             for path in sorted(OUT.iterdir()) if path.is_file() and path.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps({"pages": len(HEADS), "files": files}, indent=2))
    print("Verified PDF pages:", ", ".join(HEADS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--print", action="store_true")
    if parser.parse_args().print:
        print_pdf()
    else:
        build()
