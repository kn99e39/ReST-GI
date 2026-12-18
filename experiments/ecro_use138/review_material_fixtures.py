"""HTML and PDF comparison of fitted CoFLO materials on the owner-selected scenes."""

import argparse
import json
import shutil

import numpy as np

import review_84_101 as review
from fit_material_fixtures import MODEL, PROTO, ROOT, RUN
from render_material_fixtures import OLD


HEADS = ("WL84 · Learned coating responses", "WL101 · Learned Mirror Like response", "WL101 · Fitted SSS response")
OUT = ROOT / "evaluation/138/learned_materials"
STYLE = (review.STYLE.replace("Original WL84 and WL101 scenes", "CoFLO material continuation")
         .replace("max-height:90mm", "max-height:115mm")
         .replace("max-height:75mm", "max-height:108mm"))


def percent(v):
    return f"{100*v:.2f}%"


def read(name):
    return review.read(RUN / f"{name}.json")


def coat():
    rows, columns = [], []
    fit = {r["scene"]: r for r in read("coat_fit")}
    audit = {r["case"]: r for r in read("coat_audit")}
    for row in read("coat_render"):
        name = row["case"]
        with np.load(RUN / f"wl84_{name}.npz") as data:
            reference = data["reference"]
            scale = max(float(np.percentile(review.luminance(reference), 95)), 1e-8)
            columns.append((name, [review.tone(frame, scale) for frame in (data["learned"].mean(0), reference)]))
        a, h = row["object"], row["highlight"]
        rows.append((name, percent(fit[name]["held_debiased_l2"]), percent(a["raw_rel_l2"]),
                     percent(a["debiased_rel_l2"]), f'{a["energy"]:.3f}', f'{h["energy"]:.3f}',
                     f'{np.max(audit[name]["mean"]):.3f}'))
    review.montage("wl84", columns, ("CoFLO fitted", "Physical reference"))
    return (review.section(HEADS[0], "<p>The stock CoFLO walker evaluates a positive fitted residual for scattering through the "
                           "coating and off the conductor. Analytic outer Fresnel reflection remains in the response. The physical row "
                           "uses the archived independent WL138 path-tracing reference.</p>"
                           + review.rendered_image("wl84", "Original pose and point lights. 512 × 512, 256 + 256 spp per frame. Shared exposure within each column.")
                           + review.table(("Original case", "Held response L2", "Object raw L2", "Object debiased L2",
                                           "Object energy ratio", "Highlight energy ratio", "Max sampled reflectance"), rows)
                           + "<p>Held response and debiased object errors account for independent split variance. Energy and errors use linear RGB. "
                           "A zero corrected value means the residual was below the split-variance estimate. "
                           "Reflectance is the largest sampled RGB mean across the seven tested incidence angles. "
                           "<a href='coat_render.json'>Image metrics</a> · <a href='coat_audit.json'>Reflectance audit</a></p>"))


def tour(row, material, index):
    key = "near" if material == "Mirror Like" else "sss"
    with np.load(RUN / f"wl101_{key}.npz") as learned, np.load(OLD / f"wl101_{key}.npz") as old:
        b, e = [learned[s].mean(0) for s in ("base", "edit")]
        t0, t1 = old["base_total"], old["edit_total"]
        scale = max(float(np.percentile(review.luminance(t1), 95)), 1e-8)
        changes = [review.luminance(change) for change in (e[..., 2, :]-b[..., 2, :], old["edit_h"]-old["base_h"])]
        span = max(float(np.percentile(np.abs(changes[1]), 98)), 1e-8)
        norm = [np.clip(change/span, -1, 1) for change in changes]
        neutral = np.asarray([.92, .94, .94])
        hue = [[.10, .38, .67], [.78, .30, .12]]
        signed = [neutral+np.abs(x[..., None])*(np.where(x[..., None] < 0, hue[0], hue[1])-neutral) for x in norm]
        s0, s1 = [s["state"] for s in row["states"]]
        columns = ((f"Original state {s0}", [review.tone(b[..., :3, :].sum(-2), scale), review.tone(t0, scale)]),
                   (f"Original state {s1}", [review.tone(e[..., :3, :].sum(-2), scale), review.tone(t1, scale)]),
                   ("H change · edit − base", signed))
        review.montage(f"wl101_{key}", columns, ("CoFLO fitted", "Physical reference"))
    summaries = []
    for state in row["states"]:
        metrics = state["result"]
        summaries.append((state["state"], percent(metrics["full"]["total"]["raw_rel_l2"]),
                          percent(metrics["stationary"]["total"]["raw_rel_l2"]),
                          f'{metrics["stationary"]["total"]["energy"]:.3f}', percent(state["response_path_energy_share"])))
    d = row["differences"]["stationary"]
    lead = ("The fitted GGX kernel returns an outgoing flux weight at each mirror-panel hit. Unchanged materials keep their original closure."
            if key == "near" else "The fitted homogeneous extinction and RGB survival weights are used at each collision and in uncollided transport. "
            "The geometry determines entry and first exit, with the original isotropic phase and index match.")
    diagnostic = ""
    if key == "near":
        paired = read("near_same_stream")["records"]
        residual = max(r["metrics"]["full"]["relative_l2_of_difference_in_means"] for r in paired)
        diagnostic = (f" The shared-stream GGX control gives a maximum full-frame relative L2 of {residual:.2e} "
                      "with the original physical coefficients. It isolates the fitted parameters from differences in sampling. "
                      "<a href='near_same_stream.json'>Shared-stream control</a>")
    return review.section(HEADS[index],
                          f"<p>{lead} Same fitted state before and after the edit. 512 × 512, 256 + 256 spp per frame.</p>"
                          + review.rendered_image(f"wl101_{key}", f"Shared full-frame exposure. H covers events 3–6. Orange gain and blue loss, with both rows clipped at ±{span:.3g}.")
                          + review.table(("State", "Full raw L2", "Receiver raw L2", "Receiver energy ratio", "Energy on fitted-response paths"), summaries)
                          + f"<p>Receiver E2 edit residual is {d['e2']['delta_error']:.3f} relative L2; H is {d['h']['delta_error']:.3f}. "
                          f"The fitted H split disagreement is {d['h']['learned_noise']:.3f}. Raw estimates include Monte Carlo noise. "
                          "Both scene states are traced anew with identical fitted parameters. <a href='tour_render.json'>Image metrics</a>"
                          + diagnostic + "</p>")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (PROTO, *(RUN / f"{name}.json" for name in
                         ("coat_fit", "coat_audit", "coat_render", "tour_fit", "tour_render", "near_same_stream"))):
        shutil.copyfile(path, OUT / path.name)
    smooth = ROOT / "results/coflo138/wl130b_retrain/stageT/stageT.json"
    shutil.copyfile(smooth, OUT / "smooth_c2_retraining.json")
    proofs = {p.name: review.hash_file(p) for p in sorted(MODEL.glob("*.npz"))}
    (OUT / "checkpoint_sha256.json").write_text(json.dumps(proofs, indent=2) + "\n", encoding="utf-8")
    pages = [coat()]
    for index, (row, name) in enumerate(zip(read("tour_render"), ("Mirror Like", "SSS"), strict=True), 1):
        pages.append(tour(row, name, index))
    (OUT / "index.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>WL138 · CoFLO fitted responses</title><style>"
        + STYLE + "</style><body>" + "".join(pages) + "</body></html>", encoding="utf-8")


def print_pdf():
    review.print_pdf()
    path = OUT / "manifest.json"
    manifest = review.read(path)
    manifest["raw_source_sha256"] = {
        name: digest for name, digest in manifest["raw_source_sha256"].items()
        if name.endswith((".npz", ".json"))
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--print", action="store_true")
    review.OUT, review.RAW, review.QA, review.HEADS = OUT, RUN, RUN / "qa", HEADS
    (print_pdf if parser.parse_args().print else build)()
