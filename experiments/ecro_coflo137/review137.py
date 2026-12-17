"""Generate the WL137 reviewer package from raw artifacts."""

import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results/coflo137/primary"
OUT = ROOT / "evaluation/137"


def read(name):
    return json.loads((RAW / f"{name}.json").read_text(encoding="utf-8"))


def table(head, rows):
    tr = lambda row, tag: "<tr>" + "".join(f"<{tag}>{x}</{tag}>" for x in row) + "</tr>"
    return "<table>" + tr(head, "th") + "".join(tr(r, "td") for r in rows) + "</table>"


def fig(name, text):
    return f"<figure><img src='{name}.png' alt='{name}'><figcaption>{text}</figcaption></figure>"


def section(name, body):
    return f"<section><h2>{name}</h2>{body}</section>"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=175, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def composition():
    names = (("O_room", "Direct diffuse"), ("OOO_room", "O → O → O"),
             ("ODO_room", "O → D → O"), ("DO_room", "D → O"),
             ("DOO_room", "D → O → O"), ("O_camera_D_T0", "Camera transmission"))
    preview = read("SPH_512")["config"]
    size = preview["res"]
    if size != 512 or preview["spp"] != 8:
        raise ValueError("The review requires the native 512 × 512, 8 spp comparison")
    gap, heading = 20, 65
    grid = Image.new("RGB", (size * len(names) + gap * (len(names) + 1), 2 * size + heading + 2 * gap), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.truetype("segoeui.ttf", 35)
    with np.load(RAW / "SPH_512.npz") as z:
        for i, (name, title) in enumerate(names):
            x = gap + i * (size + gap)
            draw.text((x + size / 2, (heading + gap) / 2), title, fill="#163645", font=font, anchor="mm")
            for row, arm in enumerate(("learned", "lambert")):
                signal = z[f"{arm}_{name}"]
                if signal.shape != (size, size, 3) or not np.isfinite(signal).all():
                    raise ValueError(f"Invalid native RGB field: {arm}_{name} {signal.shape}")
                tone = np.maximum(signal / (1 + signal), 0)**(1/2.2)
                pixels = np.rint(np.clip(tone, 0., 1.) * 255).astype(np.uint8)
                grid.paste(Image.fromarray(pixels), (x, heading + row * (size + gap)))
    grid.save(OUT / "composition.png")


def images():
    cap = dict(np.load(RAW / "capacity_fields.npz"))
    yy, xx = np.nonzero(cap["roi"])
    box = (slice(yy.min()-7, yy.max()+8), slice(xx.min()-7, xx.max()+8))
    ref = cap["physical"][box].mean(-1)
    pid = cap["pid"][box]
    edge = np.zeros(pid.shape, bool)
    edge[1:] |= pid[1:] != pid[:-1]
    edge[:, 1:] |= pid[:, 1:] != pid[:, :-1]
    alpha = np.zeros((*pid.shape, 4))
    alpha[edge] = [.22, .78, .73, .45]
    names = [("physical", "Fine physical"), ("incoming_lumped", "7×7 input + Lambert"),
             ("incoming_gram", "Gram input + Lambert"), ("positive3", "3×3 positive"),
             ("positive5", "5×5 positive"), ("learned", "Frozen learned")]
    names = [(k, s) for k, s in names if k in cap]
    plot, ax = plt.subplots(2, len(names), figsize=(11.6, 3.45))
    for i, (name, title) in enumerate(names):
        x = cap[name][box].mean(-1)
        for j, (z, cmap, mi) in enumerate(((x, "inferno", 0), (x-ref, "RdBu_r", -ref.max()))):
            ax[j, i].imshow(z, cmap=cmap, vmin=mi, vmax=ref.max(), interpolation="nearest")
            ax[j, i].imshow(alpha, interpolation="nearest")
            ax[j, i].axis("off")
        ax[0, i].set_title(title, fontsize=9)
    save(plot, "capacity")
    composition()
    sys.path.insert(0, str(ROOT / "experiments/ecro_hist130b"))
    import analyze130b as hist
    plot, ax = plt.subplots(4, 4, figsize=(11.7, 6.2))
    for j, case in enumerate(("S128", "S129", "L132", "L155")):
        record = hist.load_probe(case)
        anchor = sum(hist.himg(record, "match", "ref", h) for h in (0, 1)) / 2
        archive = sum(hist.load_stack(case)[0]["R4a"]) / 2
        with np.load(RAW / f"hist_{case}.npz") as z:
            model = (z["candidate_0"] + z["candidate_1"]) / 2
        roi = hist.roi_of(record, hist.scene_of_wl(case))
        yy, xx = np.nonzero(roi)
        b = (slice(max(0, yy.min()-7), yy.max()+8), slice(max(0, xx.min()-7), xx.max()+8))
        scale = max(float(np.quantile(anchor[roi].mean(-1), .99)), 1e-12)
        for i, x in enumerate((anchor[b], archive[b], model[b], (model-anchor)[b])):
            ax[i, j].imshow(x.mean(-1), cmap="RdBu_r" if i == 3 else "inferno",
                            vmin=-scale if i == 3 else 0., vmax=scale, interpolation="nearest")
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            for spine in ax[i, j].spines.values():
                spine.set_visible(False)
            if j == 0:
                ax[i, j].set_ylabel(("R0", "WL130B R4a", "WL137", "Signed error")[i], fontsize=9)
        ax[0, j].set_title(case, fontsize=10)
    save(plot, "historical_frames")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    images()
    cap, tr, hist, checks, flight = [read(k) for k in ("capacity", "training", "historical", "checks", "flight_reference")]
    files = ("capacity", "training", "historical", "checks", "flight_reference", "SPH", "NONE", "SPH_moved", "SPH_rgb", "SPH_512")
    for k in files:
        shutil.copyfile(RAW / f"{k}.json", OUT / f"{k}.json")
    surface = cap["surface"]
    base = surface["positive3"]["rel_l2"]
    scene = read("SPH")
    gb = lambda n: f"{n / 2**30:.2f} GiB"
    scenes = ("SPH", "NONE", "SPH_moved", "SPH_rgb")
    pct = lambda x: f"{x:.1%}" if x is not None else "—"
    pages = []
    pages.append(section("WL137 · CoFLO scene integration",
                         f"<p class='lead'>The WL130B optical chain now composes with a shared learned functional opaque response. "
                         f"The positive 3×3 output oracle retains {base:.1%} floor ROI error at a {cap['reference_noise']:.1%} reference noise estimate.</p>"
                         + fig("composition", "Mixed D01 at native 512 × 512 and 8 camera spp per panel. Learned response above, same-state positive Lambert control below. All panels use fixed exposure. <a href='composition.png'>Open the native-resolution comparison</a>.")
                         + "<p>O denotes an opaque response and D a dielectric excursion. These are finite-order paths. The 512 × 512 rerender is for presentation. The quantitative D01 comparisons retain their original budget.</p>"))
    pages.append(section("Functional capacity before learning",
                         fig("capacity", "Same-hit first floor FIX contribution. Top shows linear HDR, bottom shows signed residual relative to the fine bridge. Teal marks patch edges. No display smoothing.")
                         + table(("Control", "HDR floor L2", "Camera L2", "Energy", "Peak", "Shape overlap", "Interior / boundary L2"),
                                 [(k, pct(v["rel_l2"]), pct(cap["isolated_camera"].get(k)), f'{v["flux_ratio"]:.3f}',
                                   f'{v["peak_ratio"]:.3f}', f'{v["overlap"]:.3f}', f'{v["interior"]:.3f} / {v["boundary"]:.3f}')
                                  for k, v in surface.items()])
                         + "<p>Fits and evaluation use independent original FIX atom streams. The 5×5 result is a bounded spatial oracle with the original 7×7 angular basis. Signed fits allow negative coefficients. The trained readout is evaluated at floor normals for the surface map and the actual directions for the camera.</p>"))
    pages.append(section("Composition, direction and prior fidelity",
                         table(("Historical scene", "Archived R4a ε / SE", "Integrated ε / SE", "Original verdict rule"),
                               [(k, f'{v["archived"]["eps"]:.3f} / {v["archived"]["se"]:.3f}',
                                 f'{v["candidate"]["eps"]:.3f} / {v["candidate"]["se"]:.3f}', v["candidate"]["verdict"])
                                for k, v in hist["metrics"].items()])
                         + "<p>WL130B sphere BOUNCE and lens FIX use original ROIs and archived independent halves. Candidate streams use 1,048,576 atoms and 16 camera samples per half. The lens includes the disjoint lens-first and room-first contributions.</p>"
                         + table(("Bank", "Floor sender hits", "Positive 3×3 next irradiance L2", "Positive 5×5 next irradiance L2"),
                                 [(k, v["floor_sender_hits"], pct(v["relative_next_irradiance"]["positive3"]),
                                   pct(v["relative_next_irradiance"].get("positive5")))
                                  for k, v in cap["next_receiver"].items()])
                         + f"<p>Dense bank mean noise is {cap['dense_reference_mean_noise']:.1%}. Independent surface-area quadrature has {flight['reference_noise']:.1%} mean noise and measures {flight['l2']['positive3']:.1%} / {flight['l2']['positive5']:.1%} next-receiver L2 for positive 3×3 / 5×5. The within-bin direction pair has equal coarse-bin moments and distinct 441 moments. Its analytic responses are {cap['direction']['physical_response'][0]:.3f} and {cap['direction']['physical_response'][1]:.3f}.</p>"
                         + f"<p>Full versus selected angular evaluation, patch batching and transport superposition agree within {max(checks[k] for k in ('operator_node_subsetting_l2','patch_chunking_l2','opaque_superposition_l2','coupling_superposition_l2')):.2e} relative L2.</p>"))
    pages.append(section("Matched historical renders",
                         fig("historical_frames", "Original WL130B reference and R4a archives, with new WL137 arms and signed HDR residuals. Each workload uses one scale derived from its reference ROI. The sphere contributes BOUNCE and the lens contributes FIX on the historical support.")
                         + "<p>Sphere energy ratio 0.744 and lens energy ratio 0.639 for the first trained integration. These differences include the consequences of the new intermediate response and, on the sphere, the preceding learned opaque sender.</p>"))
    pages.append(section("Frozen edits, memory and scope",
                         table(("D01 case", "O error", "ODO error", "OOO error", "DOO error", "Stale DO error", "Learned allocated peak"),
                               [(k, *(pct(v["learned_vs_lambert_moment_l2"].get(p)) for p in
                                      ("learned_O_room", "learned_ODO_room", "learned_OOO_room", "learned_DOO_room", "stale_DO_room")),
                                 gb(v["metrics"]["learned"]["peak_allocated"])) for k, v in [(k, read(k)) for k in scenes]])
                         + "<p>D01 errors use the same-state moment control. Edited cases use current camera geometry for both rebuilt and stale paths. Model identities come from the saved state dict file.</p>"
                         + table(("Memory boundary", "Value"),
                                 [("Training allocated / reserved", f'{gb(tr["peak_allocated"])} / {gb(tr["peak_reserved"])}'),
                                  ("3×3 / 5×5 outgoing logical FP32", f'{gb(cap["memory"]["logical"]["outgoing3_fp32"])} / {gb(cap["memory"]["logical"]["outgoing5_fp32"])}'),
                                  ("5×5 materialized versus streamed sampling", f'{flight["materialized_refinement"]["sampled_equivalence_l2"]:.2e} relative L2'),
                                  ("Incident logical FP64", gb(cap["memory"]["logical"]["incident_fp64"])),
                                  ("Peak candidate capture CUDA allocated / reserved",
                                   " / ".join(gb(max(v[k] for v in cap["memory"].values() if k in v)) for k in ("peak_allocated", "peak_reserved"))),
                                  ("Process peak working set",
                                   gb(max(v.get("process_peak_working_set") or 0 for v in cap["memory"].values())))])
                         + "<p>All-path ownership, general material support, LR3 capacity and deployment remain open. The archived WL130B runs supply the baseline. The comparison measures only the new integration path.</p>"
                         + "<p>Data " + " · ".join(f"<a href='{k}.json'>{k}</a>" for k in files) + "</p>"))
    css = """
*{box-sizing:border-box}
body{max-width:1140px;margin:20px auto;padding:0 20px;font:14px/1.4 system-ui;color:#163645}
section{border-top:2px solid #187871;padding:8px 0 18px}
h2{font-size:24px;margin:5px 0 10px}p{margin:7px 0 10px}.lead{font-size:16px}
table{border-collapse:collapse;width:100%;font-size:12px;margin:7px 0 9px}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid #c9dedd;padding:4px 6px}
th{background:#eaf5f2}figure{margin:9px 0}img{width:100%;display:block;object-fit:contain}
figcaption{color:#42616a;font-size:12px}
@page{size:A4 landscape;margin:10mm 13mm 11mm;@bottom-left{content:'WL137 · CoFLO integration';font:8pt system-ui;color:#48636c}
@bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#48636c}}
@media print{html{print-color-adjust:exact}body{max-width:none;margin:0;padding:0;font-size:10pt}
section{break-before:page}section:first-child{break-before:auto}figure,tr{break-inside:avoid}img{max-height:82mm}
img[src='historical_frames.png']{max-height:120mm}td,th{padding:3px 5px}}
"""
    (OUT / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>WL137 review</title>"
                                   + "<style>" + css + "</style><body>" + "\n".join(pages) + "</body>", encoding="utf-8")


if __name__ == "__main__":
    build()
