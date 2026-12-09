"""Frozen operating record and hash check for WL123B Stage A."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WL123A = HERE.parent / "ecro_oi123a"
PATH = HERE / "protocol_stageA.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files():
    yield from sorted(HERE.glob("*.py"))
    yield from (WL123A / f for f in (
        "tracer123a.py", "tracerC123a.py", "analyzeC123a.py", "jobs123a.py", "protocol/planA.json",
        "protocol/oi123a.json", "protocol/oi123a_c.json"))
    # The source tracers and deck configurations are versioned and immutable in this experiment.
    for d in ("ecro_si123", "ecro_d01b", "ecro_d01"):
        yield from sorted((HERE.parent / d).glob("*.py"))


def hashes():
    return {p.relative_to(REPO).as_posix(): digest(p) for p in files()}


def create():
    import analyze123b_recon as analysis
    from jobs123b_recon import ARMS, C2_OF, J
    payload = {
        "batch": "WL123B Stage A: Continuous Sender Reconstruction",
        "lineage": "WL123A, frozen close-out ee69cf72",
        "purpose": "Same-state controlled comparison. No external baseline comparison or geometry edit.",
        "hardware": "Local RTX 5080 16 GB, owner authorisation in WL123B request.",
        "environment": "Mitsuba 3.5.1 cuda_ad_rgb, backend and virtual environment reused from WL123A.",
        "probes": {"workloads": "ecro_oi123a/protocol/planA.json", "resolution": J.RES, "replicas": [0, 1], "draws_per_read": J.K_PROBE,
                   "seeds": "WL123A Stage A camera 72/probe 73 formula. Address draws separate from camera and probe walks. "
                            "Reuse exact and PC anchors only if camera replay passes the numeric checks, otherwise same-camera recomputation.",
                   "exact": "WL123A exact source, local transport and R1 ownership, exact output reference.",
                   "non_evidence": "Dev S0 ZC and O0 V0 at reduced budget, S1 ZC and L1 VTLL at full budget, wl123b_dev namespace."},
        "arms": list(ARMS),
        "class2": C2_OF,
        "representation": {
            "base": "Existing SA1m1 sender and R1 room values (conditional valid-set original cell average).",
            "change": "Local cell-centre hats, clamped at nonperiodic edges and periodic azimuth. Blend to the ring average at poles.",
            "spatial": "Equal-area sphere and lens charts; lens cap, opposite cap, rim stay separate; room rectangles stay separate.",
            "direction": "Same world direction in each neighbour's frame. Spatial centre-frame support taper ramps from z=0 to z=1/NZ. "
                         "Use original owning address when all centres are out of support. Angular interpolation is in z and azimuth.",
            "class1": "At the first object entry, choose a slot once with weight proportional to its interpolation weight. "
                      "Re-use that same slot until the inherited valid-set draw accepts. Continue the original R1 walk from that draw. "
                      "Room reconstruction applies the selected sender inside the unchanged R1 room footprint estimator.",
            "class2": "Readdress every probe replica before rejection, using its original throughput and camera block index.",
            "accounting": "Measure conditional means and radiance and cosine-weighted integrals on disjoint original-measure "
                          "queries for S128 and L132, using materialized oracle reference tables. Warm isolated GPU lookup time "
                          "separates address and RGB gather, records explicit temporary bytes and never stands for deployed runtime.",
        },
        "rules": analysis.RULES,
        "hashes": hashes(),
    }
    PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def check():
    rec = json.loads(PATH.read_text(encoding="utf-8"))
    if rec["hashes"] != hashes():
        raise SystemExit("WL123B frozen implementation hash mismatch.")
    print("WL123B protocol and implementation hashes match.", flush=True)


if __name__ == "__main__":
    {"write": create, "check": check}[sys.argv[1]]()
