"""WL126D Stage B'': qualified physical functional contract.

Re-measures the receiver incident representations of WL126C with independent
construction / evaluation halves of dense native-semantics banks, the single-
cosine diffuse measure, both the WL126B 256-coefficient P3 definition and the
324-coefficient arm WL126C actually ran, a linear
(normalised hat moment) projection of the local441 incident state beside the
historical non-linear oracle fit, and the physical chain
sender outgoing (physical / frozen WL126 A4 / A0) -> dense -> receiver state.
Native patches, 64 bins, relation rays and the global tail are untouched.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for label in ("ecro_dft126", "ecro_dft126c", "ecro_fs125b"):
    sys.path.insert(0, str(HERE.parent / label))

from ports126 import BASES, Basis, configure, dense, evaluate, json_write, local_stencil, positive_fit, scalar_projection  # noqa: E402
from data125a import read  # noqa: E402
from couple126 import PRIMARY, capture, make, receiver_selection, trace_bank  # noqa: E402
import incident126c as I  # noqa: E402

DEV = "cuda"
LOCAL441 = BASES["A4_local441"]
R16 = Basis("sh", degree=1, xy=2)
R256 = Basis("sh", degree=3, xy=4)          # WL126B incident256 (4x4 hats x SH3)
R324 = Basis("sh", degree=5, xy=3)          # the arm WL126C ran as "incident256" (3x3 hats x SH5)
HALF_STRIDE = 2500027                       # != reference_sender's internal 1000003 stream stride
SPATIAL4 = Basis("spatial", xy=2)
KINDS = ("diffuse", "shifted", "narrow", "correlated")
ARMS = ("P1_scalar64", "P2_incident16", "P3_incident256", "P3c_incident324", "P4n_local441_fit",
        "P4L_local441_linear")
SOURCES = ("phys", "A4", "A0")


def t(x, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.to(device=DEV, dtype=dtype)
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=DEV)


def rel(pred, ref):
    return float((pred - ref).abs().sum() / ref.abs().sum().clamp_min(1e-30))


# ------------------------------------------------------------ projections ---

def linear_local(q, b, y, w):
    """Normalised hat moments e_k = sum w phi_k y / sum w phi_k per native bin.

    Linear in y for fixed sample geometry; hats with no measured mass fall back
    to the (also linear) cosine-weighted bin mean. Returns [64, 441, 3]."""
    ix, hw = local_stencil(q, b, LOCAL441)                     # [n,16]
    key = (b[:, None] * LOCAL441.per_bin + ix).reshape(-1)
    ww = (hw * w[:, None]).reshape(-1)
    size = 64 * LOCAL441.per_bin
    mass = torch.zeros(size, device=DEV, dtype=torch.float64).index_add_(0, key, ww.double())
    mom = torch.zeros(size, 3, device=DEV, dtype=torch.float64).index_add_(
        0, key, ww.double()[:, None] * y.repeat_interleave(16, 0).double())
    mean = scalar_projection(q, b, y, w).double()                # [64,3]
    mass_b = mass.reshape(64, -1)
    seen = mass_b > mass_b.amax(-1, keepdim=True).clamp_min(1e-30) * 1e-6
    e = torch.where(seen[..., None], mom.reshape(64, -1, 3) / mass_b.clamp_min(1e-30)[..., None],
                    mean[:, None, :].expand(-1, LOCAL441.per_bin, -1))
    return e.float(), float((~seen).float().mean())


def nonlinear_local(q, b, y, w):
    """Historical WL126C oracle: positive 48-step fit anchored to bin means."""
    order = torch.argsort(b, stable=True)
    q, b, y, w = q[order], b[order], y[order], w[order]
    per = len(b) // 64
    assert torch.equal(b.reshape(64, per)[:, 0], torch.arange(64, device=DEV))
    coef, detail = I.fit_local(q.reshape(64, per, 4), b.reshape(64, per), y.reshape(64, per, 3),
                               w.reshape(64, per), LOCAL441)
    return coef, detail["unobserved_coefficient_fraction"]


def fit_arms(q, b, y, w):
    out = {"P1_scalar64": scalar_projection(q, b, y, w)}
    out["P2_incident16"] = I.fit_linear(q, b, y, w, R16)
    out["P3_incident256"] = I.fit_linear(q, b, y, w, R256)
    out["P3c_incident324"] = I.fit_linear(q, b, y, w, R324)
    out["P4n_local441_fit"], u_n = nonlinear_local(q, b, y, w)
    out["P4L_local441_linear"], u_l = linear_local(q, b, y, w)
    return out, {"P4n_unobserved": u_n, "P4L_unobserved": u_l}


def eval_arm(name, coef, q, b):
    if name == "P1_scalar64":
        return coef[b]
    if name == "P2_incident16":
        return dense(q, b, R16) @ coef
    if name == "P3_incident256":
        return dense(q, b, R256) @ coef
    if name == "P3c_incident324":
        return dense(q, b, R324) @ coef
    return evaluate(q, b, coef, LOCAL441)


def actions(q, y, w, albedo):
    """WL126C receiver test functionals with the single-cosine diffuse measure.

    w = cos(theta) d(omega); diffuse = albedo/pi * int phi_s(x) L cos d(omega)."""
    probe = dense(q, torch.zeros(len(q), dtype=torch.long, device=DEV), SPATIAL4)
    out = {"diffuse": (probe.T @ (y * w[:, None])) * albedo[None, :] / math.pi}
    u, v, z, p = q.unbind(-1)
    phi = p * 2 * math.pi - math.pi
    lobes = {
        "shifted": torch.exp(-((z - 0.58) / 0.11).square() - ((phi - 0.44) / 0.22).square()),
        "narrow": torch.exp(-((z - 0.72) / 0.045).square() - ((phi - 0.31) / 0.10).square()),
        "correlated": (u < 0.25 + 0.42 * v).to(q.dtype) * torch.exp(-((z - 0.53) / 0.12).square() - ((phi - 0.23) / 0.16).square()),
    }
    for name, lobe in lobes.items():
        m = w * lobe
        out[name] = (m[:, None] * y).sum(0) * albedo / m.sum().clamp_min(1e-30)
    return out


# ------------------------------------------------------------------ banks ---

def sender_values(bank, fits):
    """Frozen WL126 Stage A outgoing tables evaluated at exact sender endpoints."""
    src = t(bank["src"], torch.long)
    sq = t(bank["sq"])
    sb = t(bank["sb"], torch.long)
    out = {}
    for key, fit in fits.items():
        vals = torch.zeros(len(src), 3, device=DEV)
        coeff = t(fit["coeff"])
        for j, p in enumerate(fit["patches"]):
            k = src == int(p)
            if k.any():
                basis = BASES["A0_scalar"] if key == "A0" else LOCAL441
                vals[k] = evaluate(sq[k], sb[k], coeff[j], basis)
        out[key] = vals
    return out


def half(ctx, recv, patches, cfg, sss, seeds, fits):
    n = len(recv)
    parts = {k: [] for k in ("q", "b", "w", "phys", "h0", "h1", "A4", "A0", "hit")}
    for s in seeds:
        bank = trace_bank(ctx, recv, np.sort(patches), cfg, sss, s, 128)
        sv = sender_values(bank, fits)
        raw = t(bank["ref"])
        parts["q"].append(t(bank["q"]).reshape(n, -1, 4))
        parts["b"].append(t(bank["bn"], torch.long).reshape(n, -1))
        parts["w"].append(t(bank["ww"]).reshape(n, -1))
        parts["phys"].append(raw.mean(0).reshape(n, -1, 3))
        parts["h0"].append(raw[0].reshape(n, -1, 3))
        parts["h1"].append(raw[1].reshape(n, -1, 3))
        parts["A4"].append(sv["A4"].reshape(n, -1, 3))
        parts["A0"].append(sv["A0"].reshape(n, -1, 3))
        parts["hit"].append(t(bank["src"] >= 0, torch.bool).reshape(n, -1))
    m = len(seeds)
    out = {k: torch.cat(v, 1) for k, v in parts.items()}
    # Each bank is equal-measure; pooled quadrature weights average the banks.
    out["w"] = out["w"] / m
    return out


def cohort(ctx, cfg, sss, tag, group_name, patches, recv, fits, seeds_a, seeds_b):
    n = len(recv)
    albedo = t(ctx.mats.states[ctx.G.PMAT[recv]][:, [0, 8, 16]])
    A = half(ctx, recv, patches, cfg, sss, seeds_a, fits)
    B = half(ctx, recv, patches, cfg, sss, seeds_b, fits)
    direct_a, direct_b, direct_b_nested = [], [], []
    by_src = {s: {"direct": [], **{a: [] for a in ARMS}} for s in SOURCES}
    # pooled over receivers: [numerator, denominator]
    field = {s: {a: [0.0, 0.0] for a in ARMS} for s in SOURCES}
    field_direct = {s: [0.0, 0.0] for s in SOURCES}
    neg = {s: {a: [] for a in ARMS} for s in SOURCES}
    unobs = []
    floor_num = floor_den = 0.0
    hit_share = []
    for i in range(n):
        qa, ba, wa = A["q"][i], A["b"][i], A["w"][i]
        qb, bb, wb = B["q"][i], B["b"][i], B["w"][i]
        yb = B["phys"][i]
        direct_a.append(actions(qa, A["phys"][i], wa, albedo[i]))
        direct_b.append(actions(qb, yb, wb, albedo[i]))
        # nested: the first floor(m/2) whole banks of half B (banks are concatenated per receiver)
        mb = len(seeds_b)
        keep = max(mb // 2, 1)
        hb = keep * (len(qb) // mb)
        direct_b_nested.append(actions(qb[:hb], yb[:hb], wb[:hb] * (mb / keep), albedo[i]))
        floor_num += float((((B["h0"][i] - B["h1"][i]) / 2).abs() * wb[:, None]).sum())
        floor_den += float((yb.abs() * wb[:, None]).sum())
        hit_share.append(float(B["hit"][i].float().mean()))
        for s in SOURCES:
            ya = A[s][i]
            coefs, u = fit_arms(qa, ba, ya, wa)
            if s == "phys":
                unobs.append(u)
            by_src[s]["direct"].append(actions(qb, B[s][i], wb, albedo[i]))
            den = float((yb * wb[:, None]).abs().sum())
            field_direct[s][0] += float(((B[s][i] - yb) * wb[:, None]).abs().sum())
            field_direct[s][1] += den
            for a in ARMS:
                pred = eval_arm(a, coefs[a], qb, bb)
                field[s][a][0] += float(((pred - yb) * wb[:, None]).abs().sum())
                field[s][a][1] += den
                neg[s][a].append(float((pred * wb[:, None] < -1e-7).float().mean()))
                by_src[s][a].append(actions(qb, pred, wb, albedo[i]))

    def pooled(rows, ref):
        return {k: rel(torch.stack([r[k] for r in rows]), torch.stack([r[k] for r in ref])) for k in KINDS}

    return dict(
        receivers=[int(x) for x in recv],
        source_patches=[int(x) for x in np.sort(patches)],
        banks_per_half=len(seeds_a),
        rays_per_receiver_per_half=int(A["q"].shape[1]),
        hit_share_half_b=float(np.mean(hit_share)),
        precision_split=pooled(direct_a, direct_b),
        nested_half_vs_full=pooled(direct_b_nested, direct_b),
        # half-to-half pointwise MC spread of the reference (zero for E2: deterministic one-event ER)
        pointwise_noise_floor=floor_num / max(floor_den, 1e-30),
        unobserved_fraction=dict(P4n=float(np.mean([u["P4n_unobserved"] for u in unobs])),
                                 P4L=float(np.mean([u["P4L_unobserved"] for u in unobs]))),
        field_l1={s: {"direct": field_direct[s][0] / max(field_direct[s][1], 1e-30),
                      **{a: v[0] / max(v[1], 1e-30) for a, v in field[s].items()}} for s in SOURCES},
        negative_fraction={s: {a: float(np.mean(v)) for a, v in neg[s].items()} for s in SOURCES},
        action_l1={s: {a: pooled(v, direct_b) for a, v in by_src[s].items()} for s in SOURCES},
    )


def case(root, tag, proto):
    t0 = time.perf_counter()
    physical = Path(proto["inputs"]["physical_root"])
    fits_root = Path(proto["inputs"]["fits_root"])
    meta = json.loads(str(read(physical / "physical" / f"{tag}.npz")["meta"]))
    ctx, cfg, sss = make(tag)
    capture(ctx)
    hit, _, _ = ctx.state_rays()
    groups = meta["groups"]
    stress_name = "sphere" if sss else "panel"
    stress = np.asarray(groups[stress_name])
    broad = np.concatenate([np.asarray(v) for k, v in groups.items() if k != stress_name])
    recv = receiver_selection(ctx, hit, {"stress": stress, "opaque": broad})
    fits = {"A4": read(fits_root / tag / "A4_local441.npz"), "A0": read(fits_root / tag / "A0_scalar.npz")}
    m = proto.get("dev_banks") or proto["banks_per_half"]["sss" if sss else "er"]
    seed_base = proto["dev_seed_base"] if proto.get("dev_banks") else proto["seed_base"]
    out = {}
    for j, (name, patches) in enumerate((("stress", stress), ("opaque", broad))):
        base = seed_base + PRIMARY.index(tag) * 1207723 + j * 137743
        sa = [base + k * 172279 for k in range(m)]
        sb = [base + HALF_STRIDE + k * 172279 for k in range(m)]
        out[name] = cohort(ctx, cfg, sss, tag, name, patches, recv[name], fits, sa, sb)
        out[name]["seeds"] = dict(half_a=sa, half_b=sb)
        print(tag, name, "split", {k: round(v, 3) for k, v in out[name]["precision_split"].items()},
              round(time.perf_counter() - t0, 1), flush=True)
    out["seconds"] = time.perf_counter() - t0
    out["run"] = run_config(proto)
    return out


def amended(proto, amend):
    out = json.loads(json.dumps(proto))
    out["banks_per_half"] = dict(out["banks_per_half"], **amend.get("banks_per_half", {}))
    out["seed_base"] = amend.get("seed_base", out["seed_base"])
    return out


def run_config(proto):
    return dict(dev=bool(proto.get("dev_banks")), dev_banks=int(proto.get("dev_banks") or 0),
                banks_per_half=proto["banks_per_half"], seed_base=proto["seed_base"],
                dev_seed_base=proto["dev_seed_base"], half_stride=HALF_STRIDE)


def linearity_contract():
    """P4L projection: zero, homogeneity, superposition, constant reproduction."""
    from physical126 import rows
    b, q, _ = rows(None, None, 128, 1266977, False)
    q = t(q)
    b = t(b, torch.long)
    w = q[:, 2].clamp_min(0) * (2 * math.pi / len(q))
    g = torch.Generator(device=DEV).manual_seed(1266978)
    y1 = torch.rand(len(q), 3, device=DEV, generator=g)
    y2 = torch.rand(len(q), 3, device=DEV, generator=g)
    e1, _ = linear_local(q, b, y1, w)
    e2, _ = linear_local(q, b, y2, w)
    e12, _ = linear_local(q, b, 2 * y1 - 0.5 * y2, w)
    ez, _ = linear_local(q, b, torch.zeros_like(y1), w)
    ec, _ = linear_local(q, b, torch.ones_like(y1), w)
    recon = evaluate(q, b, ec, LOCAL441)
    return dict(superposition=rel(e12, 2 * e1 - 0.5 * e2), zero=float(ez.abs().max()),
                constant=float((recon - 1).abs().max()), positive=bool((e1 >= 0).all()))


# --------------------------------------------------------------- decision ---

DIRECTIONAL = ("shifted", "narrow", "correlated")


def decide(root, proto, contract, override=None):
    """Gate instances and the Stage B'' decision from the stored measurements.

    override maps a fixture to (directory, protocol variant) for an amended re-measurement."""
    override = override or {}
    inst = []

    def add(gate, where, value, bound, kind, qualified, resolvable=True):
        ok = value <= bound
        if not qualified:
            status = "NOT_QUALIFIED"
        elif ok:
            status = "PASS"
        elif kind == "ratio" and not resolvable:
            status = "UNRESOLVED"
        else:
            status = "FAIL"
        inst.append(dict(gate=gate, where=where, value=value, bound=bound, rule=kind, status=status))

    lin = contract
    lin_ok = lin["superposition"] <= 1e-5 and lin["zero"] == 0 and lin["constant"] <= 1e-5 and lin["positive"]
    inst.append(dict(gate="G_linear", where="contract", value=lin, status="PASS" if lin_ok else "FAIL"))
    data, invalid = {}, []
    for tag in proto["fixtures"]:
        where, variant = override.get(tag, (root, proto))
        path = Path(where) / f"stageBpp_{tag}.json"
        if not path.exists():
            invalid.append(f"missing {tag}")
            continue
        data[tag] = json.loads(path.read_text())
        if data[tag].get("run") != run_config(variant):
            invalid.append(f"run configuration {tag}")
    for tag, d in data.items():
        er = tag.startswith("E2")
        st = d["stress"]
        prec = st["precision_split"]
        fl = st["field_l1"]["phys"]
        c = min(fl[a] for a in ("P1_scalar64", "P2_incident16", "P3_incident256", "P3c_incident324"))
        add("G_field", tag, fl["P4L_local441_linear"], 0.9 * c, "ratio", True, c >= 2 * st["pointwise_noise_floor"])
        act = st["action_l1"]["phys"]
        p3 = {k: min(act["P3_incident256"][k], act["P3c_incident324"][k]) for k in KINDS}
        q = {k: prec[k] <= 0.10 for k in KINDS}
        add("G_narrow_inherited", tag, act["P4L_local441_linear"]["narrow"], 0.9 * p3["narrow"], "ratio",
            q["narrow"], p3["narrow"] >= 2 * prec["narrow"])
        for k in DIRECTIONAL:
            c = min(act["P1_scalar64"][k], p3[k])
            if er:
                add("G_directional", f"{tag}/{k}", act["P4L_local441_linear"][k], 0.9 * c, "ratio", q[k], c >= 2 * prec[k])
            else:
                add("G_directional", f"{tag}/{k}", act["P4L_local441_linear"][k], c + 0.03, "margin", q[k])
            a4 = st["action_l1"]["A4"]["P4L_local441_linear"][k]
            a0 = st["action_l1"]["A0"]["P1_scalar64"][k]
            if er:
                add("G_chain", f"{tag}/{k}", a4, 0.9 * a0, "ratio", q[k], a0 >= 2 * prec[k])
            else:
                add("G_chain", f"{tag}/{k}", a4, a0 + 0.03, "margin", q[k])
        neg = st["negative_fraction"]["phys"]
        add("G_negative", tag, neg["P4L_local441_linear"],
            min(neg["P3_incident256"], neg["P3c_incident324"]) + 0.02, "margin", True)
        for cohort_name in ("stress", "opaque"):
            co = d[cohort_name]
            qd = co["precision_split"]["diffuse"] <= 0.10
            add("G_diffuse", f"{tag}/{cohort_name}", co["action_l1"]["phys"]["P4L_local441_linear"]["diffuse"],
                co["action_l1"]["phys"]["P1_scalar64"]["diffuse"] + 0.03, "margin", qd)
            add("G_chain", f"{tag}/{cohort_name}/diffuse", co["action_l1"]["A4"]["P4L_local441_linear"]["diffuse"],
                co["action_l1"]["A0"]["P1_scalar64"]["diffuse"] + 0.03, "margin", qd)
    status = [i["status"] for i in inst]
    if invalid or not lin_ok:
        outcome = "INVALID_EXPERIMENT"
    elif "FAIL" in status:
        outcome = "STOP_REPRESENTATION_LIMIT"
    elif "NOT_QUALIFIED" in status or "UNRESOLVED" in status:
        outcome = "INCONCLUSIVE"
    else:
        outcome = "PASS"
    failing = sorted({i["gate"] for i in inst if i["status"] == "FAIL"})
    return dict(outcome=outcome, invalid=invalid, failing_gates=failing,
                counts={s: status.count(s) for s in ("PASS", "FAIL", "UNRESOLVED", "NOT_QUALIFIED")},
                instances=inst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--protocol", type=Path, default=HERE / "protocol126D.json")
    p.add_argument("--tags", nargs="+", default=list(PRIMARY))
    p.add_argument("--dev-banks", type=int, default=0, help="development smoke: banks per half, dev seeds")
    p.add_argument("--amendment", default="", help="protocol amendment key whose fixture re-measurement to run")
    a = p.parse_args()
    configure()
    proto = json.loads(a.protocol.read_text())["stageBpp"]
    proto["dev_banks"] = a.dev_banks
    if a.amendment:
        full = json.loads(a.protocol.read_text())
        amend = full["stageBpp_amendments"][a.amendment]
        base = dict(proto)
        proto = amended(proto, amend)
        a.tags = amend["fixtures"]
        a.root.mkdir(parents=True, exist_ok=True)
        for tag in a.tags:
            path = a.root / f"stageBpp_{tag}.json"
            if path.exists():
                assert json.loads(path.read_text()).get("run") == run_config(proto)
                continue
            json_write(path, case(a.root, tag, proto))
        contract = json.loads((Path(base["output"]) / "contract_linear_local.json").read_text())
        override = {tag: (a.root, proto) for tag in a.tags}
        json_write(a.root / "decision_stageBpp.json", decide(base["output"], base, contract, override))
        print("Stage B'' amendment finished", flush=True)
        return
    a.root.mkdir(parents=True, exist_ok=True)
    json_write(a.root / "contract_linear_local.json", linearity_contract())
    for tag in a.tags:
        path = a.root / f"stageBpp_{tag}.json"
        if path.exists():
            old = json.loads(path.read_text()).get("run")
            assert old == run_config(proto), f"{path} was written by a different run configuration: {old}"
            continue
        json_write(path, case(a.root, tag, proto))
    if not a.dev_banks and set(a.tags) == set(proto["fixtures"]):
        contract = json.loads((a.root / "contract_linear_local.json").read_text())
        json_write(a.root / "decision_stageBpp.json", decide(a.root, proto, contract))
    print("Stage B'' measurements finished", flush=True)


if __name__ == "__main__":
    main()
