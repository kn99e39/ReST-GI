"""Build the WL138 reviewer package for the original WL84 and WL101 scenes."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review138 import rendered_image, section, table


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/coflo138/wl84_wl101"
RAW = RUN / "primary"
OUT = ROOT / "evaluation/138/wl84_wl101"
QA = RUN / "qa"
HEADS = ("WL84 · Coated materials", "WL101 · Mirror Like", "WL101 · SSS")
STYLE = """
*{box-sizing:border-box}body{margin:24px auto;padding:0 20px;max-width:1180px;color:#16383e;font:14px/1.4 system-ui}
section{border-top:3px solid #237969;padding:6px 0 12px}h2{margin:5px 0 7px;font-size:24px}p{margin:7px 0}
table{width:100%;border-collapse:collapse;font-size:12px;margin:6px 0}th,td{text-align:left;border-bottom:1px solid #cededb;padding:3px 7px}
th{background:#e8f3ef}a{color:#116354}figure{margin:6px 0}figure img{display:block;width:100%;max-height:101mm;object-fit:contain}
figcaption{font-size:11.5px;color:#3d595c;margin-top:3px}
@page{size:A4 landscape;margin:9mm 13mm 10mm;
@bottom-left{content:'WL138 · Original WL84 and WL101 scenes';font:8pt system-ui;color:#496575}
@bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#496575}}
@media print{html{print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}
section+section{break-before:page}tr,figure{break-inside:avoid}
figure img{max-height:90mm}section+section figure img{max-height:75mm}th,td{padding:2px 6px}}
"""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def luminance(rgb):
    return rgb @ [0.2126, 0.7152, 0.0722]


def tone(rgb, scale):
    x = np.maximum(rgb, 0) / scale
    return (x / (1 + x)) ** (1/2.2)


def pixels(a):
    return Image.fromarray(np.rint(np.clip(a, 0, 1)*255).astype(np.uint8))


def montage(name, columns, row_labels):
    size, gap, top, label = 512, 16, 52, 250 if len(row_labels) > 1 else 0
    nrow = len(columns[0][1])
    canvas = Image.new("RGB", (label + len(columns)*(size+gap)-gap, top + nrow*(size+gap)-gap), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("segoeui.ttf", 28)
    color = "#16383e"
    for iy, title in enumerate(row_labels):
        if title:
            draw.text((label-15, top+iy*(size+gap)+size/2), title, anchor="rm", font=font, fill=color)
    for ix, (title, frames) in enumerate(columns):
        x = label+ix*(size+gap)
        draw.text((x+size/2, top/2), title, anchor="mm", font=font, fill=color)
        for iy, frame in enumerate(frames):
            assert frame.shape == (size, size, 3) and np.isfinite(frame).all()
            canvas.paste(pixels(frame), (x, top+iy*(size+gap)))
    canvas.save(OUT / f"{name}.png")


def wl84_section(rows):
    columns, stats = [], []
    for row in rows:
        name = row["case"]
        with np.load(RAW / f"wl84_{name}.npz") as z:
            rgb = z["reference"]
            scale = max(float(np.percentile(luminance(rgb[z["object"]]), 90)), 1e-8)
            columns.append((name, [tone(z["candidate"], scale), tone(rgb, scale)]))
        a, h = row["object"], row["highlight"]
        stats.append((name, f'{a["energy"]:.3f}', f'{h["energy"]:.3f}',
                      f'{a["raw_rel_l2"]:.3f} / {a["ref_noise"]:.3f}', f'{a["debiased_rel_l2"]:.3f}'))
    montage("wl84", columns, ("CoFLO physical", "WL84 reference"))
    return section(HEADS[0], "<p>Three original held cases, pose 0, original camera and point lights. Frames use independent 256 + 256 spp at 512 × 512.</p>"
                   + rendered_image("wl84", "Both rows use the original stochastic layered BSDF. Exposure is shared between rows in each column.")
                   + table(("Original case", "Object energy ratio", "Highlight energy ratio", "Object L2 / reference split noise", "Object debiased L2"), stats)
                   + "<p>The object mask includes the layered sphere and cube. The highlight mask uses three times the median reference luminance inside the object mask. Metrics use linear RGB. A truncated zero debiased L2 indicates an unresolved residual.</p>"
                   + "<p>CoFLO executes its original physical camera walker. The active learned opaque checkpoints have no binding for these coated material inputs. <a href='wl84.json'>Measurements</a></p>")


def wl101_section(row, case, index):
    base, edit = [s["state"] for s in row["states"]]
    with np.load(RAW / f"wl101_{case}.npz") as z:
        old, new = z["base_total"], z["edit_total"]
        values = luminance(new)
        scale = max(float(np.percentile(values[values > 0], 95)), 1e-8)
        difference = luminance(z["edit_h"] - z["base_h"])
        span = max(float(np.percentile(np.abs(difference[values > 0]), 98)), 1e-8)
        norm = np.clip(difference/span, -1, 1)
        neutral = np.asarray([.92, .94, .94])
        end = np.where(norm[..., None] < 0, [.10, .38, .67], [.78, .30, .12])
        signed = neutral + np.abs(norm[..., None])*(end-neutral)
        main = ((f"State {base} · physical reference", [tone(old, scale)]),
                (f"State {edit} · physical reference", [tone(new, scale)]),
                ("Change in H · edit − base", [signed]))
        montage(f"wl101_{case}", main, ("",))
    stats = []
    for region, families in row["results"].items():
        label = ("Panel" if case == "near" else "Sphere") if region == "stationary" else "Full frame"
        for family, values in families.items():
            stats.append((label, family.upper(), f'{values["signed_mean_pct"]:+.2f}%',
                          f'{values["change_l2"]:.3f}', f'{values["delta_noise"]:.3f}',
                          f'{values["signed_debiased_change_sq"]:+.4f}'))
    material = ("Original GGX panel with α = 0.01." if case == "near"
                else "Original index-matched participating sphere with entry-to-first-exit transport.")
    receiver = row["results"]["stationary"]
    h, e2 = receiver["h"], receiver["e2"]
    finding = (f"The E2 pattern changes across the panel while its mean changes by {e2['signed_mean_pct']:+.2f}%. "
               "The H estimate has greater split disagreement."
               if case == "near"
               else f"On the sphere, H changes by {h['change_l2']:.3f} relative L2 with {h['delta_noise']:.3f} split noise. "
                    "This sample budget gives little separation between the H change and sampling noise.")
    return section(HEADS[index], f"<p>Original {row['workload']} timed-tour edit {base} → {edit}. Fixed light and camera. {material} "
                   "Each frame uses 256 + 256 spp at 512 × 512.</p>"
                   + rendered_image(f"wl101_{case}", f"Physical full frames share exposure. H contains events 3–6. Blue indicates loss and orange gain in linear H luminance, clipped at ±{span:.3g} for display.")
                   + table(("Region", "Events", "Mean change / edited mean", "Relative L2 change", "Split noise", "Debiased change²"), stats)
                   + f"<p>The stationary receiver mask contains {row['stationary_pixels']:,} pixels visible in both states. "
                   "Change is the error from reusing the pre-edit physical frame. Split noise estimates Monte Carlo uncertainty in that change. "
                   + finding + "</p>"
                   + "<p>The original WL101 physical adapter generates both states. The current CoFLO learned path has no matching material, geometry and outgoing-field binding. "
                   "There is no measured frozen-weight edit or learned area-light result on these fixtures. <a href='wl101.json'>Measurements</a></p>")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("wl84.json", "wl101.json"):
        shutil.copyfile(RAW / f, OUT / f)
    pages = [wl84_section(read(RAW / "wl84.json")["rows"])]
    rows = read(RAW / "wl101.json")["rows"]
    for index, (row, case) in enumerate(zip(rows, ("near", "sss"), strict=True), 1):
        pages.append(wl101_section(row, case, index))
    (OUT / "index.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>WL138 · Original scenes</title><style>"
        + STYLE + "</style><body>" + "".join(pages) + "</body></html>", encoding="utf-8")


def print_pdf():
    import pypdfium2 as pdf
    from PIL import ImageOps

    QA.mkdir(parents=True, exist_ok=True)
    tag = time.time_ns()
    path = QA / f"report-{tag}.pdf"
    edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
    subprocess.Popen([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                      f"--user-data-dir={QA / str(tag)}", f"--print-to-pdf={path}", (OUT / "index.html").as_uri()],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        try:
            if path.read_bytes().rstrip().endswith(b"%%EOF"):
                break
        except (FileNotFoundError, PermissionError):
            pass
        time.sleep(.25)
    else:
        raise RuntimeError("Edge did not finish printing")
    doc = pdf.PdfDocument(path)
    assert len(doc) == len(HEADS), len(doc)
    sheet = Image.new("RGB", (1180, 830), "#e1ece9")
    for i, head in enumerate(HEADS):
        page = doc[i]
        text = page.get_textpage().get_text_bounded()
        assert head in text and f"{i+1} / {len(HEADS)}" in text, text[:350]
        preview = page.render(scale=1.45).to_pil().convert("RGB")
        preview.save(QA / f"page-{i+1}.png")
        sheet.paste(ImageOps.contain(preview, (570, 400)), (10+i%2*590, 10+i//2*415))
    doc.close()
    sheet.save(QA / "review.png")
    shutil.copyfile(path, OUT / "index.pdf")
    sources = {p.name: hash_file(p) for p in sorted(RAW.iterdir()) if p.is_file()}
    files = {p.name: {"bytes": p.stat().st_size, "sha256": hash_file(p)}
             for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps({
        "pages": len(HEADS), "pixels_per_frame": [512, 512],
        "raw_source_directory": RAW.relative_to(ROOT).as_posix(),
        "raw_source_sha256": sources, "files": files
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Verified PDF has {len(HEADS)} pages.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--print", action="store_true")
    (print_pdf if cli.parse_args().print else build)()
