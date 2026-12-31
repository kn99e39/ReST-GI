"""report140.py --commit abc [--only 140D|140E]: the reviewer packages evaluation/140D (LR3 and BMW27) and evaluation/140E (the three Spaceship scenes, both stages), from the pictures of pictures.sh, price.sh and experiments/coflo140e (picture.sh, moments.sh, moments69.sh; untracked, results/)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--commit", required=True); ap.add_argument("--only", choices=("140D", "140E")); a = ap.parse_args(); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); used = []
D, E, R = ROOT / "results/coflo140d/pictures", ROOT / "results/coflo140e/pictures", Path("C:/Projects/ReST-GI_wt144/results/position_free/data/refs")
def load(p): used.append(Path(p)); return np.load(p)
def reference(p): z = load(p); return (z["R0"].sum(1) + z["EMIT"]).mean(0).astype(float)


def sheet(path, rows):
    """rows: [(name, path-traced image, [(title, image)])]: images above, their absolute error in the shown image below, one scale for all."""
    n = 1 + max(len(r[2]) for r in rows); fig, ax = plt.subplots(2 * len(rows), n, figsize=(6.6 * n, 8.0 * len(rows)), squeeze=False, constrained_layout=True)
    for q in ax.ravel(): q.set_xticks([]), q.set_yticks([]), q.set_visible(False)
    for i, (name, y, images) in enumerate(rows):
        q = ax[2 * i, 0]; q.set_visible(True); q.imshow(shown(y)); q.set_title(f"{name}: path traced", fontsize=13, loc="left")
        for j, (t, x) in enumerate(images, 1):
            q = ax[2 * i, j]; q.set_visible(True); q.imshow(shown(x.astype(float))); q.set_title(t, fontsize=13, loc="left"); q = ax[2 * i + 1, j]; q.set_visible(True)
            h = q.imshow(np.abs(shown(x.astype(float)) - shown(y)).mean(2), cmap="magma", vmin=0, vmax=.1)
    fig.colorbar(h, ax=ax, orientation="horizontal", fraction=.012, pad=.01, aspect=80, extend="max").set_label("absolute error of the shown image (0 to 1)"); fig.savefig(path, dpi=70, bbox_inches="tight"); plt.close(fig)


def package(number, title, log, intro, figures, tables, numbers):
    out = ROOT / "evaluation" / number; pics = "".join(f'<figure><img src="{p}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
    (out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style></head><body><h1>{title}</h1>{intro}{tables}{pics}<p>Record: {log}</p></body></html>', encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf"); (out / "summary.json").write_text(json.dumps(dict(numbers, worklog=log, commit=a.commit, date="2026-12-31"), indent=1), encoding="utf8")
    (out / "manifest.json").write_text(json.dumps(dict(worklog=log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={p.as_posix(): sha(p) for p in used}), indent=1), encoding="utf8"); used.clear(); print(out, [p.name for p in out.iterdir()])


# ---------------------------------------------------------------------------- 140D
if a.only != "140E":
    o = ROOT / "evaluation/140D"; o.mkdir(parents=True, exist_ok=True); im = lambda n: load(D / f"{n}.npz")["image"]
    sheet(o / "01_lr3_at_rest_and_with_the_sofa_moved.png", [("LR3 at rest", reference(R / "lr3_rest.npz"), [("no learned light, 47.8 %", im("lr3_present_1_nothing_rest")), ("before the repair, 3.56 %", im("lr3_present_1_new_rest")), ("repaired, new weights, 3.37 %", im("lr3_repaired_repaired_rest"))]),
        ("LR3, sofa 40 cm", reference(R / "lr3_sofa_40_cm.npz"), [("no learned light, 48.0 %", im("lr3_present_1_nothing_sofa_40_cm")), ("before the repair, 3.51 %", im("lr3_present_1_new_sofa_40_cm")), ("repaired, new weights, 3.35 %", im("lr3_repaired_repaired_sofa_40_cm"))])])
    sheet(o / "02_bmw27_at_rest_and_with_a_car_moved.png", [("BMW27 at rest", reference(R / "bmw27_rest.npz"), [("price 4e-4, 3.27 %", im("bmw_rest_repaired_rest")), ("default states (price 4e-5), 1.68 %", im("bmw_default_price_rest"))]),
        ("one car by 10 % of its length", reference(R / "bmw27_one_car_10_percent_of_its_length.npz"), [("price 4e-4, 3.44 %", im("bmw_one_car_10___o_repaired_one_car_10_percent_of_its_length"))])])
    held = [["LR3, weights of f090410f's inputs, on those inputs", "2.09", "4.8"], ["LR3, the same weights on the repaired inputs", "2.12", "4.9"], ["LR3, trained on the repaired inputs", "2.10", "4.7"], ["BMW27, trained on the repaired inputs", "7.1", "7.0"]]
    image = [["LR3 before the repair", "3.56", "3.51"], ["LR3 repaired, the same weights", "3.39", "3.38"], ["LR3 repaired, new weights", "3.37", "3.35"], ["BMW27, price 4e-4", "3.27", "3.44"], ["BMW27, default states (RTX 3090)", "1.68", "-"]]
    package("140D", "WL140D: LR3 and BMW27 trained on the merged partition", "docs/worklogs/140D_WORKLOG_LR3_AND_BMW27_ON_THE_MERGED_PARTITION.md",
        f"<p>Trained on LabServer69 (RTX 3090), 1,500 placements, 6,000 steps, one seed; pictures on the RTX 5080 but where said otherwise, commit {a.commit}. Two halves of 64 samples a pixel, no Reconstructor; errors in blocks of 8 x 8 pixels, free of noise, standard error .1 %. The repaired code is that of WL158F with the cure of a launch that did not end (worklog, section 3).</p>",
        [("01_lr3_at_rest_and_with_the_sofa_moved.png", "LR3. The repair of the exposure lowers the error; training again on it adds nothing beyond the noise."), ("02_bmw27_at_rest_and_with_a_car_moved.png", "BMW27. States ten times as coarse as the default, taken to fit 12 GB, had doubled the error. Specks on the floor and a part of its red reflection stay wrong with the default states; they do not come from the generator.")],
        table(["light per patch at held placements, %", "all patches", "movable objects"], held) + table(["error of the picture, %", "at rest", "object moved"], image), dict(held=held, pictures=image))

# ---------------------------------------------------------------------------- 140E
if a.only != "140D":
    o = ROOT / "evaluation/140E"; o.mkdir(parents=True, exist_ok=True); F, WAYS = (0, 16, 32), (("no learned light", "none"), ("generator", "many_1"), ("every order", "orders")); B = lambda v: v[:360, :640].astype(float).reshape(45, 8, 80, 8, 3).mean((1, 3))
    first = dict(original=("1.44 %, 39.36 dB", ".98 %, 39.71 dB", ".93 %, 39.67 dB"), pillars=("2.93 %, 37.74 dB", "1.11 %, 39.01 dB", "1.25 %, 38.89 dB"), floor=("5.58 %, 33.62 dB", "2.23 %, 38.29 dB", "2.71 %, 37.75 dB")); second, figures, tables = {}, [], ""
    for k, (w, name) in enumerate((("original", "The original scene"), ("pillars", "The scene with 16 coloured pillars"), ("floor", "The scene with pillars and a bright floor")), 2):
        z = {t: load(E / f"{w}_moments_{n}.npz") for t, n in WAYS}; rows, second[w] = [], {}
        for f in F:
            y = z["generator"][f"reference_{f}"].astype(float); images = []
            for t, _ in WAYS:
                x = z[t][f"image_{f}"].astype(float); e = 100 * np.linalg.norm(B(x) - B(y)) / np.linalg.norm(B(y)); d = -10 * np.log10(((shown(x) - shown(y)) ** 2).mean()); second[w].setdefault(t, {})[f] = [round(float(e), 2), round(float(d), 2)]; images.append((f"{t}: {e:.2f} %, {d:.2f} dB", x))
            rows.append((f"frame {f}", y, images))
        n = f"{k:02d}_{w}_ship_in_motion.png"; sheet(o / n, rows); figures.append((n, f"{name}, frames 0, 16 and 32 of the motion, one set of weights from 1,500 placements." + ("" if w == "original" else " Under the ship the floor is too bright with the generator: its light lies nearly even on floor patches of 5 m.")))
        tables += table([f"{w}: error in blocks of 8 x 8 pixels, and of the shown image", *(f"frame {f}" for f in F)], [[t, *(f"{second[w][t][f][0]:.2f} %, {second[w][t][f][1]:.2f} dB" for f in F)] for t, _ in WAYS])
    [load(E / f"{w}_rest_1.npz") for w in first]; figures.append(("01_three_spaceship_scenes_first_stage.png", "The first stage as it was made on 2026-12-30 (code f090410f, before the repair of worklog 158F): the ship at frame 0, weights from that placement alone. Its numbers on the present code are in the last table."))
    held = [["ship, where the camera reads it", "12.6", "13.0", "23.3"], ["chain surfaces", "16.3", "17.2", "24.1"], ["canopy", "6.2", "7.7", "11.3"], ["floor and backdrop", "18.7", "9.4", "2.7"], ["pillars", "-", "2.9", "3.3"]]
    tables += table(["light per patch at 8 held placements, %", "original", "pillars", "floor"], held) + table(["first stage, one placement (frame 0), same code", "no learned light", "generator", "every order"], [[k, *v] for k, v in first.items()])
    package("140E", "WL140E: generators for three Spaceship scenes, the ship in motion", "docs/worklogs/140E_WORKLOG_THREE_SPACESHIP_SCENES_FOR_THE_COMPARISON.md",
        f"<p>Trained on LabServer69 (RTX 3090): 1,500 placements, 6,000 steps, 11 to 27 minutes a scene, one seed; code {a.commit}. Pictures 640 x 360, 256 samples a pixel, no Reconstructor, against path tracing with 32,768 samples; the original scene on the RTX 5080, the two others on the RTX 3090. Every order: 16 orders by repeated coupling, without a generator. No times were taken.</p>",
        figures, tables, dict(second_stage=second, held=held, first_stage=first))
