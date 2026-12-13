"""WL130 existing opaque H2 compatibility regression (WL126D Stage C1 learned functional H2 chain behind the WL130 interface).

The historical WL126D opaque response is executed unchanged: the learned Sender (alpha source moments -> local441 outgoing
state b) is constructed by WL126D's own Sender class and loaded from its Stage C1 checkpoint; coupling C_F (Group.couple +
Group.project, the half-A dense-bank endpoints and the P4L / P1 projection) and the learned Receiver (-> 21 test functionals
T) are WL126D's own objects. OpaqueK only declares the opaque semantics of the WL130 boundary-response interface: one side
(exterior), no transmitted branch, no interior port; it adds no computation.

regression(out_json): on the FLOOR group (cohort E2_T0 / opaque, family BEAMD: the only group of the opaque receiver cohort,
5 patches, 16 receivers) and the FF / SS modular checkpoints of both seeds:
  (a) bitwise: b, coupled hits y and T (given the identical receiver state e) through the wrapper vs an independently
      constructed WL126D Sender / the WL126D code path, on the held configurations of the WL126D evaluation (same input
      tensor for both paths); e and T end to end against a same-path rerun control, because WL126D's projection (CUDA
      sparse CSR @ dense) is not run-to-run deterministic (measured: spmm_nondeterminism);
  (b) WL126D evaluate_arm run with the wrapper in the sender / receiver slots, every stored metric vs the run json;
  (c) checkpoint file / parameter hashes before and after, and the stored WL126D parameter digests;
  (d) wall time of the group build and of one evaluation.
Run: python opaque130.py results/mch130/dev/opaque/regression.json
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

torch.cuda.set_per_process_memory_fraction(0.4)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
D126 = HERE.parent / "ecro_dft126d"
sys.path.insert(0, str(D126))
import learn126d as L  # noqa: E402  (its own sys.path setup: ecro_dft126 / ecro_dft126c / ecro_fs125b ...)

C1 = REPO / "results" / "dft126d" / "stageC1"
PROTOCOL = D126 / "protocol126D.json"


# ------------------------------------------------------------------------------------------------------------- the wrapper
class OpaqueK:
    """Opaque boundary response of the WL130 interface, backed by a WL126D H2 learned Sender.

    respond_moments(alpha) = Sender.forward(alpha): alpha [B, n_is, n_ia, 3] (functional: 7x7 spatial x 3x3 within-bin hat
    moments; scalar: native s) -> b [B, n_os, n_oa, 3] (functional: local441 outgoing state; scalar: one value per address).
    Opaque: the response has only the exterior reflected branch (K_ee); K_ie / K_ei / K_ii do not exist."""

    sides = ("ext",)
    has_transmission = False
    interior_port = None

    def __init__(self, sender, arm):
        assert isinstance(sender, L.Sender)
        self.sender = sender
        self.arm = arm
        self.functional_in, self.functional_out, self.angular = L.ARMS[arm]

    @classmethod
    def from_checkpoint(cls, group, path):
        st = torch.load(path, map_location="cpu")
        snd = L.Sender(group.geo, st["arm"]).to(L.DEV)
        L.load_params(snd, st["sender"])       # strict on parameters: no unexpected key, missing keys == the geometry buffers
        snd.eval()
        return cls(snd, st["arm"]), st

    @torch.no_grad()
    def respond_moments(self, alpha):
        return self.sender.forward(alpha)

    def __call__(self, alpha):                 # sender slot of WL126D evaluate_arm
        return self.respond_moments(alpha)


class OpaqueChain:
    """Composed opaque H2 chain alpha -> K -> C_F -> R executed through OpaqueK and WL126D's own coupling / receiver."""

    def __init__(self, group, K, receiver):
        self.g, self.K, self.rcv = group, K, receiver
        self.fout = K.functional_out

    @torch.no_grad()
    def couple(self, b):
        return self.g.couple(b, self.fout)                       # incident hit values y [B, H, 3]

    @torch.no_grad()
    def project(self, y):
        return self.g.project(y, self.fout)                      # receiver incident state e

    @torch.no_grad()
    def receive(self, e, albedo=None):
        return self.rcv(e, self.g.albedo if albedo is None else albedo)   # T [B, n_recv, 21]

    @torch.no_grad()
    def transport(self, alpha):
        b = self.K.respond_moments(alpha)
        return b, self.receive(self.project(self.couple(b)))


# ---------------------------------------------------------------------------------------------------------------- helpers
def sha_file(p):
    return L.sha_file(Path(p))


def sha_state(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def maxabs(a, b):
    return float((a - b).abs().max()) if a.numel() else 0.0


def flat_diff(stored, new, prefix=""):
    """Leaf-by-leaf stored vs recomputed (both numbers and the absolute difference)."""
    out = {}
    for k, v in stored.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat_diff(v, new[k], key + "/"))
        else:
            out[key] = dict(stored=v, recomputed=new[k], abs_diff=abs(v - new[k]), rel_diff=abs(v - new[k]) / max(abs(v), 1e-30))
    return out


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def code_drift(run):
    """Hashes recorded in the WL126D C1 run identity vs the files on disk now."""
    cur = {"script": sha_file(L.__file__), "workload": sha_file(L.W.__file__), "ports": sha_file(sys.modules["ports126"].__file__)}
    rec = {"script": run["script_sha256"], "workload": run["workload_sha256"], "ports": run["ports_sha256"]}
    mods = {}
    for name, h in run["modules_sha256"].items():
        if name in ("__main__", "__mp_main__"):                  # learn126d's own entry point (covered by "script")
            continue
        m = sys.modules.get(name)
        f = getattr(m, "__file__", None) if m else None
        mods[name] = None if f is None else (sha_file(f) == h)
    return dict(main_files_equal={k: cur[k] == rec[k] for k in cur},
                modules_equal_or_not_loaded=mods, all_loaded_equal=all(v is not False for v in mods.values()))


# ------------------------------------------------------------------------------------------------------------- regression
def regression(out_json, group_name="FLOOR", arms=("FF", "SS"), seeds=None):
    out_json = Path(out_json).resolve()
    os.chdir(REPO)                                               # WL126D protocol paths are repo-relative
    L.configure()
    full = json.loads(PROTOCOL.read_text())
    proto = full["stageC1"]
    c0p = dict(full["stageC0"], dev_banks=0)
    c0_root = Path(proto["c0_root"])
    seeds = seeds or proto["training"]["seeds"]
    run_ident = json.loads((C1 / "run_identity.json").read_text())
    spec = L.GROUPS[group_name]
    f0 = L.FAMILIES[spec["families"][0]]
    key = (f0["tag"], f0["cohort"])
    cohort_families = [f for f, sp in L.FAMILIES.items() if (sp["tag"], sp["cohort"]) == key]
    res = dict(group=group_name, cohort=list(key), cohort_families=cohort_families, c0_root=str(c0_root),
               interface=dict(cls="OpaqueK", sides=list(OpaqueK.sides), has_transmission=OpaqueK.has_transmission,
                              interior_port=OpaqueK.interior_port),
               env=dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(0), memory_fraction=0.4),
               code_drift=code_drift(run_ident))

    # -- group build (as learn126d.main)
    t0 = sync()
    co = L.W.Cohort(f0["tag"], f0["cohort"], c0p, False)
    t1 = sync()
    g = L.Group(co, cohort_families, c0_root, c0p["seed_base"])
    t2 = sync()
    res["timing"] = dict(cohort_build_s=t1 - t0, group_build_s=t2 - t1, total_build_s=t2 - t0)

    # -- control: WL126D's receiver projection (CUDA sparse CSR @ dense, P1 / Pm) is not run-to-run deterministic on identical
    #    input (float32 accumulation order), even under torch.use_deterministic_algorithms; T therefore cannot be bitwise
    #    between two executions of the unchanged WL126D path either. Measured here on a fixed random hit field.
    gen = torch.Generator(device=L.DEV).manual_seed(1301300)
    Y = torch.rand(len(g.h_src), 12, device=L.DEV, generator=gen)
    nd = {}
    for name, M in (("P1", g.P1), ("Pm", g.Pm)):
        a = M @ Y
        nd[name] = max(float(((M @ Y) - a).abs().max()) for _ in range(8))
        nd[name + "_rel"] = nd[name] / float(a.abs().max())
    res["spmm_nondeterminism"] = dict(max_abs_rerun_diff=nd, reruns=8,
                                      note="identical input, identical CSR matrix; the only non-bitwise stage of the WL126D chain")

    # -- cohort receivers (stored WL126D checkpoints; digest checked)
    receivers = {}
    for functional in (False, True):
        ck = C1 / "checkpoints" / f"receiver_{key[0]}_{key[1]}_{'F' if functional else 'S'}.pt"
        st = torch.load(ck, map_location="cpu")
        rcv = L.load_params(L.Receiver(functional, g.node_mass[functional]).to(L.DEV), st["params"])
        rcv.eval()
        assert L.digest(rcv) == st["info"]["digest"], ck
        receivers[functional] = dict(model=rcv, digest=st["info"]["digest"], file=str(ck.relative_to(REPO)), sha256=sha_file(ck))

    held = {(f, sp): g.items(f, (sp,)) for f in spec["families"] for sp in sorted({c["split"] for c in g.configs[f]}) if sp != "train"}
    res["held_configs"] = {f"{f}/{sp}": len(v) for (f, sp), v in held.items()}
    res["checkpoints"] = {}
    first_eval = True
    for arm in arms:
        for sd in seeds:
            stem = f"{group_name}__{arm}__modular__{sd}"
            ckp = C1 / "checkpoints" / f"{stem}.pt"
            stored = json.loads((C1 / "runs" / f"{stem}.json").read_text())["result"]
            r = dict(checkpoint=str(ckp.relative_to(REPO)))
            file_before = sha_file(ckp)
            K, st = OpaqueK.from_checkpoint(g, ckp)
            assert (st["arm"], st["seed"], st["supervision"]) == (arm, sd, "modular")
            assert st["run"] == run_ident, "checkpoint from a different WL126D run configuration"
            orig = L.load_params(L.Sender(g.geo, arm).to(L.DEV), st["sender"]).eval()   # independent WL126D Sender
            rcv = receivers[K.functional_out]
            chain = OpaqueChain(g, K, rcv["model"])
            state_before = sha_state(st["sender"])
            dig_before = L.digest(K.sender)
            r["hash"] = dict(file_sha256_before=file_before, state_sha256_before=state_before, digest_before=dig_before,
                             stored_sender_digest=stored["sender_digest"], stored_receiver_digest=stored["receiver_digest"],
                             sender_digest_matches_stored=dig_before == stored["sender_digest"],
                             receiver_digest_matches_stored=rcv["digest"] == stored["receiver_digest"],
                             independent_sender_digest_equal=L.digest(orig) == dig_before)

            # (a) bitwise wrapped vs WL126D code path on the held configurations (chunk 4, as evaluate_arm)
            fin, fout = K.functional_in, K.functional_out
            bit = {}
            T_wrap_all = {}
            for (f, sp), items in held.items():
                m = dict.fromkeys(("b", "y", "e", "T_end_to_end", "T_given_same_e", "rerun_b", "rerun_y", "rerun_e", "rerun_T"), 0.0)
                Tw = []
                for i in range(0, len(items), 4):
                    part = items[i:i + 4]
                    x = torch.cat([g.inputs(ff, [c], fin) for ff, c in part])
                    with torch.no_grad():                                        # WL126D code path (evaluate_arm)
                        b0 = orig(x)
                        y0 = g.couple(b0, fout)
                        e0 = g.project(y0, fout)
                        T0 = rcv["model"](e0, g.albedo)
                        b0r = orig(x)                                            # same-path rerun control
                        y0r = g.couple(b0r, fout)
                        e0r = g.project(y0r, fout)
                        T0r = rcv["model"](e0r, g.albedo)
                    b1, T1 = chain.transport(x)                                  # wrapped chain
                    y1 = chain.couple(b1)
                    e1 = chain.project(y1)
                    Ts = chain.receive(e0)                                       # wrapped receiver on the identical state
                    for k_, (a_, b_) in dict(b=(b1, b0), y=(y1, y0), e=(e1, e0), T_end_to_end=(T1, T0), T_given_same_e=(Ts, T0),
                                             rerun_b=(b0r, b0), rerun_y=(y0r, y0), rerun_e=(e0r, e0), rerun_T=(T0r, T0)).items():
                        m[k_] = max(m[k_], maxabs(a_, b_))
                    Tw.append(T1.cpu().numpy())
                T_wrap_all[(f, sp)] = np.concatenate(Tw)
                bit[f"{f}/{sp}"] = dict(configs=len(items), **{f"max_abs_{k_}": v for k_, v in m.items()},
                                        bitwise_b_y_T_given_e=(m["b"] == 0.0 and m["y"] == 0.0 and m["T_given_same_e"] == 0.0),
                                        # e / T end to end: same order as the same-path rerun (SpMM accumulation order only)
                                        end_to_end_within_rerun_control=(m["e"] <= 4 * max(m["rerun_e"], 1e-7)
                                                                         and m["T_end_to_end"] <= 4 * max(m["rerun_T"], 1e-9)))
            r["bitwise"] = bit

            # (b) WL126D evaluate_arm with the wrapper in the sender / receiver slots vs the stored run json
            ta = sync()
            ev = {f"{f}/{sp}": L.evaluate_arm(g, K, chain.receive, arm, items) for (f, sp), items in held.items()}
            tb = sync()
            if first_eval:
                r["timing_note"] = "first evaluation includes the physical half-A hit regeneration of the held configurations (cached)"
            first_eval = False
            r["eval_seconds"] = tb - ta
            cmp_ = {}
            for k, v in ev.items():
                cmp_[k] = flat_diff(stored["held"][k], v)
            r["metrics"] = cmp_
            r["metrics_max_abs_diff"] = max(d["abs_diff"] for s in cmp_.values() for d in s.values())
            # composed metric directly from the wrapped-chain T of (a)
            own = {}
            for (f, sp), items in held.items():
                ref = np.stack([g.data[f]["T"][c, 1] for _, c in items])
                ke = L.kind_errors(T_wrap_all[(f, sp)], ref)
                own[f"{f}/{sp}"] = {k: dict(stored=stored["held"][f"{f}/{sp}"]["composed"][k], recomputed=v,
                                            abs_diff=abs(stored["held"][f"{f}/{sp}"]["composed"][k] - v)) for k, v in ke.items()}
            r["composed_from_wrapped_chain"] = own
            r["composed_from_wrapped_chain_max_abs_diff"] = max(d["abs_diff"] for s in own.values() for d in s.values())

            # (c) parameters unchanged
            after = {k: v.detach().cpu() for k, v in K.sender.named_parameters()}
            r["hash"].update(file_sha256_after=sha_file(ckp), state_sha256_after=sha_state(after), digest_after=L.digest(K.sender))
            r["hash"]["unchanged"] = (r["hash"]["file_sha256_after"] == file_before and r["hash"]["digest_after"] == dig_before
                                      and r["hash"]["state_sha256_after"] == state_before)
            res["checkpoints"][stem] = r
            print(stem, "bitwise", {k: v["bitwise_b_y_T_given_e"] for k, v in bit.items()}, "metric max|d|", r["metrics_max_abs_diff"],
                  "eval s", round(r["eval_seconds"], 1), flush=True)
            del K, orig, chain
            torch.cuda.empty_cache()

    cks = res["checkpoints"].values()
    res["summary"] = dict(
        all_bitwise_b_y_T_given_e=all(b["bitwise_b_y_T_given_e"] for c in cks for b in c["bitwise"].values()),
        all_end_to_end_within_rerun_control=all(b["end_to_end_within_rerun_control"] for c in cks for b in c["bitwise"].values()),
        max_abs_T_end_to_end=max(b["max_abs_T_end_to_end"] for c in cks for b in c["bitwise"].values()),
        max_abs_T_rerun_control=max(b["max_abs_rerun_T"] for c in cks for b in c["bitwise"].values()),
        spmm_nondeterminism=res["spmm_nondeterminism"],
        all_params_unchanged=all(c["hash"]["unchanged"] for c in cks),
        all_digests_match_stored=all(c["hash"]["sender_digest_matches_stored"] and c["hash"]["receiver_digest_matches_stored"] for c in cks),
        max_metric_abs_diff=max(c["metrics_max_abs_diff"] for c in cks),
        max_metric_rel_diff=max(d["rel_diff"] for c in cks for s in c["metrics"].values() for d in s.values()),
        max_composed_from_chain_abs_diff=max(c["composed_from_wrapped_chain_max_abs_diff"] for c in cks),
        metrics_exact=all(c["metrics_max_abs_diff"] == 0.0 for c in cks),
        peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    L.json_write(out_json, res)
    return res


if __name__ == "__main__":
    regression(Path(sys.argv[1]))
