"""Create the WL136 review HTML from frozen evidence and rendered figures."""

from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evaluation/136"
SCENES = ["SPH", "SPH_short", "SPH_edge", "SPH_moved", "SPH_rgb"]


def get(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def table(headers, rows):
    head = "".join(f"<th>{x}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def figure(name, description):
    return f'<figure><img src="{name}.png" alt="{escape(description, quote=True)}"><figcaption>{description}</figcaption></figure>'


def flow(items):
    cells = [f"<div><b>{title}</b><br>{body}</div>" for title, body in items]
    return f'<div class="flow" style="--columns:{len(items)}">' + "".join(cells) + "</div>"


def page(title, content, cover=False):
    heading = "h1" if cover else "h2"
    klass = ' class="cover"' if cover else ""
    eyebrow = '<small>ReST-GI / CoFLO · Worklog 136</small>' if cover else ""
    return f"<section{klass}>{eyebrow}<{heading}>{title}</{heading}>{content}</section>"


def fmt(x, n=3):
    return f"{x:.{n}f}"


def build():
    d = {n: get(n) for n in SCENES}
    s, moved = [d[k] for k in ("SPH", "SPH_moved")]
    t = get("training_audit")
    positions = {r["scene"]: r for r in get("placement")}
    scales = get("display_scales")
    stress = get("roi_capacity_check")["SPH"]
    hist = s["archive"]
    f = s["surface"]["fields"]
    cam = s["camera"]["fields"]
    direction = s["directional"]
    noise = s["surface"]["split_mean_noise_rel_l2"]
    positive = "output_nnls"
    learn = "learned_13211"

    pages = []
    cards = flow([
        ("Physical anchor", f"Independent FIX splits agree to {noise:.1%} mean-field normalized L2 on the frozen surface ROI."),
        ("Native input", f"Lambert action on mass-lumped moments gives {f['native_lambert']['roi']['rel_l2']:.1%} error."),
        ("Existing output hats", f"Best fitted positive output coefficients leave {f[positive]['roi']['rel_l2']:.1%} error."),
        ("Authentic learned receiver", f"Frozen seeds give {f[learn]['roi']['rel_l2']:.1%} and {f['learned_13212']['roi']['rel_l2']:.1%}."),
    ])
    pages.append(page("Functional receiver fidelity and information loss",
                      "<p class='lead'>The smooth sphere concentrates light at a scale the current patch hats cannot reconstruct. "
                      "The native input encoding spreads the footprint before the learned receiver acts, and the learned action leaves a further gap to the fitted output.</p>"
                      + cards + figure("camera", "Isolated first floor vertex. Every column uses the same FIX exits, positions, camera samples and contribution ownership. The bottom row shows linear signed error. Teal lines mark carrier patches.")
                      + "<p>WL136 is a bounded fidelity qualification. The execution track is paused after WL135B. No production correction or training was performed.</p>", cover=True))

    historic_table = table(
        ["WL132 arm", "Optical K", "Query", "Receiver and room", "PASS2", "Indirect NMSE ± SE", "ROI L2", "ROI energy", "ROI peak", "Shape overlap"],
        [(arm, opt, query, receive, pass2, f"{row['whole'][0]:.4f} ± {row['whole_jackknife_se']:.4f}",
          fmt(row["roi"]["rel_l2"]), fmt(row["roi"]["energy"]), fmt(row["roi"]["peak"]), fmt(row["roi"]["shape_overlap"]))
         for arm, opt, query, receive, pass2 in
         [("D2P", "PhysK", "Physical", "Lambert bridge / physical", "Physical",),
          ("D2", "PhysK", "H2", "H2 / H2", "Off"),
          ("D3a", "LearnK", "H2", "H2 / H2", "H2"),
          ("D3b", "LearnK", "H2", "H2 / H2", "H2"),
          ("D3S", "LearnK", "Scalar", "Scalar / scalar", "Off"),
          ("D4Q", "LearnK", "Physical", "H2 / H2", "Physical"),
          ("D4R", "LearnK", "H2", "Lambert bridge / H2", "Off")]
         for row in [hist["arms"][arm]]])
    pages.append(page("The archived smooth-sphere failure",
                      figure("archive", "Rows show the complete image, indirect image, linear HDR close-up and signed error against the path trace. Display uses one fixed transform. Linear ROI panels share one scale. Red denotes excess and blue deficit.")
                      + historic_table
                      + f"<p>Frozen V0 ROI center (row, column) = {hist['roi_center']}, {hist['roi_pixels']} floor pixels. Reference halves disagree by {hist['ref_split_rel_l2']:.1%}. Ordinary floor ROI errors are {hist['arms']['D2P']['ordinary']['rel_l2']:.1%} D2P and {hist['arms']['D3a']['ordinary']['rel_l2']:.1%} D3. D3 preserves regional energy while losing roughly half the peak.</p>"))

    pages.append(page("Historical and integrated contracts",
                      flow([("WL125B and WL126D", "7×7 spatial × 3×3 incident hats; positive functional moments."),
                            ("WL126D outgoing", "3×3 spatial × 7×7 outgoing hats; separate sender and directional receiver, conditional dense coupling."),
                            ("WL130A/B", "Dielectric boundary atoms with exact exterior flight; physical Lambert bridge on a spatial grid."),
                            ("WL132 opaque receive", "3×3 spatial hats × 64 incident bin integrals; rank-16 per-node response. 3×3 angular hats only at output.")])
                      + table(["Contract", "Implementation and scope"],
                              [("Native ECRO / WL125B", "Native stores one value per patch and direction bin. The 441-moment source extension used exact visibility and direct moment-weighted action; direct diffuse action is insensitive to a redistribution within a bin."),
                               ("WL126B/C/D", "Compact 16-D dense closure lost directional receipt. WL126C tested 3×3 × SH5 and 441 local moments. WL126D qualified selected 441 sender/receiver controls under dedicated support and trained closures. Native relation limitations and failed historical arms persist."),
                               ("WL128 / WL130", "WL128 records exterior flight, event order and fine receiver maps. WL130 preserves concentrated dielectric atoms and samples the 3.125 cm Lambert room state. WL130A adds smooth camera paths; WL130B verifies four matched sphere/lens cases with limited HIGH coverage."),
                               ("WL132 / WL133–135B", "WL132 uses actual patch hit/endpoint charts, mass-normalized deposits and a broadcast Q/P tail. Later execution candidates retain their historical measurements, including WL135B’s exact 205 component arrays and XRI on the trained D01 carrier.")])
                      + "<p>Every archived Stage D arm admits BOUNCE and BOUNCEM. D2, D4R and D3S omit PASS2, and learned continuation has different deposit-tail limits. D2P and D4R count any receiver in the historical witness-B column. Whole-frame arm differences are descriptive.</p>"
                      + "<p>Original and Amendment 4 central verdicts remain <b>NOT_SUPPORTED</b>. B6 and V2 are unresolved. V10 ownership and V11 completeness stay open. Rough camera-side continuation is incomplete.</p>"))

    pages.append(page("Receiver dataflow and angular loss",
                      flow([("Admit", "Exact exiting FIX atoms at the first valid opaque room hit. Store flux ΔΦ with no second cosine factor."),
                            ("Encode", "Deposit h̃<sub>s</sub> ΔΦ/(A m̃<sub>s</sub>) using the bin of −w. Close flux independently per family."),
                            ("Respond", "At each spatial node multiply the 64-bin irradiance vector by c to get 16 latent values per channel."),
                            ("Read", "Contract a and φ with the latent; use same h̃ and outgoing angular hats g. Integrate over primary camera samples.")])
                      + figure("angular", "Three highest-flux floor incident bins. Their sub-bin fractions differ from the constant-radiance cosine measure. The current receiver consumes their coarse bin totals.")
                      + table(["Measured boundary", "Result"],
                              [("Directional held-out error", f"Native/coarse Gram {direction['native_bin_rel_l2']:.3f} / {direction['projected_bin_rel_l2']:.3f}; coarse reference split mean noise {direction['native_bin_noise']:.3f}."),
                               ("Sub-bin collapse", f"Neutral redistribution residual {direction['loss_subbin_neutral_rel_l2']:.3f}; reference split mean noise {direction['subbin_noise']:.3f}. Both are in equal-area floor cells with 2 × 2 sub-bins."),
                               ("Equal-input replay", f"Moving unit flux within native bin {t['paired_direction']['bin']} gives bitwise-equal native moments and latent output. A 441-moment historical encoding separates the pair (moment L1 {t['paired_direction']['historical_moment_l1']:.2f})."),
                               ("Physical estimand", "E is flux per unit area by incident bin. For this floor, L = ρE/π. Within-bin angles affect directional readout in other materials. The measured Lambert footprint uses the incident angular sum.")])))

    keys = [("native_lambert", "Native input → Lambert"), ("gram_lambert", "Exact moments → Gram → Lambert"),
            ("output_ls", "Signed output LS"), (positive, "Positive output NNLS"),
            ("span_13211", "Positive latent, fixed a and φ"), (learn, "Authentic H2 13211"), ("learned_13212", "Authentic H2 13212")]
    pages.append(page("Input, capacity and receiver action",
                      figure("surface", "Top row shows linear floor irradiance E and outgoing L in their own units. The next rows show signed and absolute outgoing-radiance residuals. Teal marks the unchanged floor patches.")
                      + table(["Intervention", "Floor L2", "Camera L2", "Energy", "Peak", "Shape overlap", "Interior L2", "Boundary L2"],
                              [(label, fmt(f[k]["roi"]["rel_l2"]), fmt(cam[k]["rel_l2"]), fmt(f[k]["roi"]["energy"]),
                                fmt(f[k]["roi"]["peak"]), fmt(f[k]["roi"]["shape_overlap"]), fmt(f[k]["interior"]), fmt(f[k]["boundary"])) for k, label in keys])
                      + f"<p>Independent fit and held-out atoms share the optical contract. Native point evaluation agrees with the explicit positive hat contraction to {s['oracle']['native_eval_rel_l2']:.2e}. A post hoc fit restricted to the ROI yields {stress['independently_fitted_signed']:.3f} signed and {stress['independently_fitted_positive']:.3f} positive held-out L2. The underlying limitation persists when prioritizing the footprint.</p>"))

    pages.append(page("Spatial generality and ordinary transport",
                      figure("poses", "Physical first-vertex fields, learned fields and signed residuals from fresh scene-dependent FIX transport. All panels share the principal pose linear scale. Crops follow the footprint on the unchanged carrier.")
                      + table(["Pose", "Centroid (x, z), m", "Patch", "Edge distance, mm", "Reference noise", "Native → Lambert", "Positive oracle", "Learned 13211 / 13212"],
                              [(k, " / ".join(fmt(x) for x in positions[k]["x_z_metres"]), positions[k]["patch"],
                                fmt(positions[k]["distance_to_edge_m"] * 1000, 1), fmt(v["surface"]["split_mean_noise_rel_l2"]),
                                fmt(v["surface"]["fields"]["native_lambert"]["roi"]["rel_l2"]),
                                fmt(v["surface"]["fields"][positive]["roi"]["rel_l2"]),
                                " / ".join(fmt(v["surface"]["fields"][f"learned_{j}"]["roi"]["rel_l2"]) for j in (13211, 13212)))
                               for k, v in d.items()])
                      + "<p>Short and edge poses interpolate the existing sphere edit and have isolated FIX references. The full move and RGB change also use archived path-traced frames. Ordinary floor pixels provide a focused full-frame control. Transfer to a separately qualified sharp reflector remains unmeasured.</p>"))

    witness, quant = t["fix_floor"], t["training_quantiles"]
    causal = [
        ("H1 · integration contract", "A historical retained mode collapses in WL132.", "Within-bin pair and source audit", "Identical current response, distinct 441 moments. Different estimands limit frame transfer.", "Supported for interface difference"),
        ("H2 · input encoding", "Same endpoints yield a broader native irradiance field.", "Native moments, exact Gram and bridge", "Mass-lumped and best signed inputs miss substantial spatial structure. Angle loss is separate for Lambert.", "Supported"),
        ("H3 · output capacity", "Even correct coefficients miss the peak and shape.", "Held-out signed and positive output fits", "Residual persists with oracle coefficients and frozen angular factors, including inside patches.", "Supported in these poses"),
        ("H4 · learned action", "Same-input physical action or an output oracle changes the field.", "Matched Lambert action and frozen-factor latent fit", "Learned improves native Lambert L2 slightly, but misses the oracle and changes energy/shape. Output constraint remains.", "Partially supported"),
        ("H5 · supervision", "FIX excitation lies outside opaque training support.", "Archive source concentration and target audit", "Strong distribution and target-family gap. Training-vs-fit causal split needs a matched teacher intervention.", "Partially supported"),
        ("H6 · readout", "The chart evaluator corrupts supplied coefficients.", "Independent contraction and exact runtime replay", "Agreement near 5e−8; patch-local discontinuities arise in represented fields.", "Not supported for evaluator defect"),
        ("H7 · ownership", "The error disappears if the admitted contribution is fixed.", "Same-hit, first-vertex comparison and flux closure", "Distortion persists on precisely matched support. Learned tails and full-frame V10 remain open.", "Not supported here; global open"),
    ]
    pages.append(page("Causal findings and remaining decisions",
                      table(["Hypothesis", "Prediction", "Control", "Actual observation and limit", "Verdict"], causal)
                      + f"<p>Across {t['training_light_fields']} opaque source fields, the largest single-patch share is {quant[-1][1]:.1%}, compared with {witness[1]:.1%} for FIX. The largest single-bin share is {quant[-1][2]:.1%} in training and {witness[2]:.1%} for FIX. The pointwise loss supervises event-2 opaque radiance deviations under area × solid angle sampling. Its repeat variance is unresolved in the examined archive.</p>"
                      + "<p>The existing space improves on scalar but cannot recover the observed footprint at these scales under the tested projections. A change to encoder, output space or supervision requires a separate architecture decision. No shared implementation defect was established.</p>"))

    cap = s["capture"]
    pages.append(page("Protocol, provenance and reproduction",
                      f"<p>Original source {cap['git']}. Working protocol <code>receiver136_v1</code> SHA-256 <code>{cap['protocol_sha256']}</code>. The pose supplement was frozen after the principal and original move runs and before the two newly interpolated poses.</p>"
                      + table(["Artifact or contract", "Identity"],
                              [("Opaque checkpoint 13211", f"<code>{cap['checkpoints']['13211']['file']}</code>"),
                               ("Opaque checkpoint 13212", f"<code>{cap['checkpoints']['13212']['file']}</code>"),
                               ("Optical checkpoint", f"<code>{cap['optical_checkpoint']}</code>"),
                               ("Carrier chart", f"<code>{cap['chart']}</code>"),
                               ("SPH relation", f"<code>{cap['relation']}</code>"),
                               ("SPH moved relation", f"<code>{moved['capture']['relation']}</code>"),
                               ("Sampling", "4,194,304 atoms per fit / test A / test B, 262,144 per chunk. Supplement poses use 1,048,576 atoms per split. Linear maps use 7.8125 mm cells; camera uses original V0 at 128² with 16 primary samples."),
                               ("Uncertainty", "Independent atom splits and independent archived frame batches. Whole-frame NMSE subtracts sampling variance and reports a delete-one jackknife SE. The frozen protocol records the ROI, units, seed and sampling budgets."),
                               ("Display", f"Archive HDR scale {scales['archive']:.3g} and isolated camera scale {scales['isolated_camera']:.3g}. Tone uses (L/(1+L))^(1/2.2). HDR metrics use unmodified values.")])
                      + "<pre>python experiments/ecro_receiver136/capture.py SPH\npython experiments/ecro_receiver136/analyze.py SPH\n"
                      + "Repeat for SPH_moved, SPH_rgb, SPH_short and SPH_edge.\n"
                      + "python experiments/ecro_receiver136/audit.py\npython experiments/ecro_receiver136/check_projection.py\n"
                      + "python experiments/ecro_receiver136/figures.py\npython experiments/ecro_receiver136/package.py</pre>"
                      + "<p>Evidence includes <a href='SPH.json'>SPH</a>, <a href='SPH_moved.json'>moved</a>, <a href='SPH_rgb.json'>RGB</a>, <a href='SPH_short.json'>short</a>, <a href='SPH_edge.json'>edge</a>, <a href='training_audit.json'>training audit</a>, <a href='roi_capacity_check.json'>ROI stress fit</a> and the <a href='principal_hdr_crop.npz'>linear HDR crop</a>.</p>"))

    css = """
*{box-sizing:border-box}body{margin:22px auto;padding:0 24px;max-width:1220px;color:#173444;font:15px/1.36 system-ui,'Segoe UI',sans-serif}
h1{font-size:32px;line-height:1.07;margin:7px 0 12px}h2{font-size:24px;margin:5px 0 10px}p{margin:7px 0 10px}a{color:#146b66}
section{border-top:1px solid #c6dadd;padding:9px 0 14px}.cover{border-top:3px solid #147877}.lead{font-size:16px}
.flow{display:grid;grid-template-columns:repeat(var(--columns),1fr);gap:7px;margin:8px 0 11px}.flow div{background:#edf5f3;border-top:2px solid #247a77;padding:7px 9px}
table{border-collapse:collapse;width:100%;font-size:12px;margin:6px 0}td,th{text-align:left;vertical-align:top;padding:4px 6px;border-bottom:1px solid #d9e5e5}th{background:#eaf4f2}
figure{margin:4px 0 8px}img{display:block;width:100%;object-fit:contain}figcaption,small{font-size:11.5px;color:#47616e}
code,pre{font-family:Consolas,monospace;font-size:.89em}pre{white-space:pre-wrap;background:#f1f6f5;padding:8px}
@page{size:A4 landscape;margin:9mm 13mm 11mm;@bottom-left{content:'WL136 · Reviewer package';font:8pt system-ui;color:#496573}
@bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#496573}}
@media print{html{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:9.5pt}
h2{font-size:20pt}section{break-before:page;padding:5px 0 0}.cover{break-before:auto}tr,figure{break-inside:avoid}
table{font-size:8pt}img{max-height:105mm}img[src='archive.png']{max-height:101mm}
img[src='surface.png'],img[src='poses.png']{max-height:96mm}img[src='camera.png']{max-height:90mm}}
"""
    html = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>WL136 | Functional receiver fidelity</title><style>" + css
            + "</style></head><body>\n" + "\n".join(pages) + "\n</body></html>\n")
    (OUT / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
