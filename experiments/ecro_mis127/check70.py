"""vislab70 readiness checks for the WL127 copy (non-evidence; writes only under the dev root given).

    python check70.py env     DEV_ROOT                  interpreter / Mitsuba / Dr.Jit / torch versions, variant, device
                                                         name, and that this process holds memory on GPU 0 only
    python check70.py banks   DEV_ROOT EVIDENCE_ROOT    regenerates pilot_panel00 nee_0 / mis_0 (evidence seeds, 64
                                                         proposals) for both scenes from the dev fixture and compares
                                                         them with the LabServer69 banks; nothing is written to EVIDENCE_ROOT
    python check70.py compare DEV_ROOT REF69_ROOT       compares the test127 reports of this machine with the LabServer69
                                                         dev reports (same code, same dev seeds): values and timings

Cross-machine bitwise equality is reported, not required.
"""

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TIMING = re.compile(r"seconds|per_step|wall|peak_mib|timings")
SCENES = ("bmw", "lr3")


def save(path, data):
    def clean(x):
        if isinstance(x, float) and not math.isfinite(x):
            return repr(x)
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(data), indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def env(dev):
    sys.path.insert(0, str(HERE))
    import area127
    import torch
    mi, dr = area127.mi, area127.dr
    out = dict(python=sys.version.split()[0], executable=sys.executable,
               CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
               CUDA_DEVICE_ORDER=os.environ.get("CUDA_DEVICE_ORDER"),
               mitsuba=mi.__version__, mitsuba_file=mi.__file__, drjit=dr.__version__, variant=mi.variant(),
               numpy=np.__version__, torch=torch.__version__, torch_cuda=torch.version.cuda)
    assert out["CUDA_VISIBLE_DEVICES"] == "0" and out["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert out["mitsuba_file"].startswith(os.environ["RT117_MI_DIR"]), out["mitsuba_file"]
    assert out["variant"] == "cuda_ad_rgb", out["variant"]
    # Dr.Jit work on the device, then a torch allocation; both must land on GPU 0 (bus 01:00.0).
    x = mi.Float(np.arange(1 << 10, dtype=np.float32))     # integer sums below 2^24: exact in float32
    total = float(dr.sum(x*2)[0])
    assert total == float(np.arange(1 << 10).sum()*2), total
    t = torch.ones(1 << 24, device="cuda")
    torch.cuda.synchronize()
    out["torch_device"] = torch.cuda.get_device_name(0)
    out["torch_device_count"] = torch.cuda.device_count()
    assert "3090" in out["torch_device"] and out["torch_device_count"] == 1, out
    # Inside the run70.sh container only host GPU 0 (bus 01:00.0) exists; outside it, CUDA_VISIBLE_DEVICES pins it.
    smi = lambda q: subprocess.run(["nvidia-smi", q, "--format=csv,noheader"], capture_output=True, text=True,
                                   check=True).stdout.split("\n")
    out["nvidia_smi_visible"] = [x for x in smi("--query-gpu=index,name,pci.bus_id") if x]
    out["in_container"] = Path("/.dockerenv").exists()
    if out["in_container"]:
        assert len(out["nvidia_smi_visible"]) == 1 and out["nvidia_smi_visible"][0].endswith("01:00.0"), out
    time.sleep(2)
    apps = [x for x in smi("--query-compute-apps=gpu_bus_id,pid,used_memory") if x]
    out["own_compute_apps"] = [a for a in apps if a.split(",")[1].strip() == str(os.getpid())]
    assert all(a.split(",")[0].strip().endswith("01:00.0") for a in out["own_compute_apps"]), apps
    del t
    save(dev/"check70_env.json", out)
    print(json.dumps(out, indent=1))


def compare_arrays(a70, a69):
    a70, a69 = np.asarray(a70), np.asarray(a69)
    row = dict(shape70=list(a70.shape), shape69=list(a69.shape), dtype70=str(a70.dtype), dtype69=str(a69.dtype))
    if a70.shape != a69.shape:
        row["comparable"] = False
        return row
    x, y = a70.astype(np.float64), a69.astype(np.float64)
    d = np.abs(x-y)
    row.update(comparable=True, bitwise_equal=bool(np.array_equal(a70, a69, equal_nan=True)),
               differing_elements=int(np.count_nonzero(d)), max_abs=float(d.max()) if d.size else 0.,
               rel_l1=float(d.sum()/max(np.abs(y).sum(), 1e-300)), sum70=float(x.sum()), sum69=float(y.sum()))
    return row


def banks(dev, evidence):
    sys.path.insert(0, str(HERE))
    from area127 import T, targets
    from scene127 import lights
    out = {}
    for scene in SCENES:
        xml = dev/scene/"scene.xml"
        assert xml.exists(), "run test127 units first (it prepares the dev fixture)"
        lr = T.L3.LR3(str(xml))
        em = lights(lr)
        seed = 1278000000+(scene == "lr3")*100000           # pilot127.pilot, panel 0, replica 0
        out[scene] = {}
        for arm in ("nee", "mis"):
            tick = time.perf_counter()
            r = targets(lr, em[0], 64, seed, arm)
            sec = time.perf_counter()-tick
            with np.load(evidence/scene/"pilot_panel00"/f"{arm}_0.npz", allow_pickle=False) as f:
                ref = dict(f)
            assert int(ref["seed"]) == seed and int(ref["spp"]) == 64 and str(ref["arm"]) == arm
            keys = sorted(k for k in ref if k not in ("seconds", "seed", "spp", "arm"))
            assert set(keys) <= set(r), (keys, sorted(r))
            out[scene][arm] = dict(seed=seed, seconds70=sec, seconds69=float(ref["seconds"]),
                                   arrays={k: compare_arrays(r[k], ref[k]) for k in keys})
            print("BANK", scene, arm, round(sec, 2), {k: (v.get("bitwise_equal"), v.get("rel_l1"))
                                                       for k, v in out[scene][arm]["arrays"].items()}, flush=True)
    save(dev/"check70_banks.json", out)


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path+(str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, path+(str(i),))
    else:
        yield path, x


def compare(dev, ref):
    out = {}
    for f69 in sorted(ref.glob("test_*.json")):
        f70 = dev/f69.name
        if not f70.exists():
            out[f69.name] = dict(missing70=True)
            continue
        a = dict(leaves(json.loads(f70.read_text())))
        b = dict(leaves(json.loads(f69.read_text())))
        values, timings, mismatched, only = [], [], [], sorted("/".join(p) for p in set(a) ^ set(b))
        for p in sorted(set(a) & set(b)):
            x, y, name = a[p], b[p], "/".join(p)
            if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                if x != y:
                    mismatched.append(dict(key=name, v70=x, v69=y))
                continue
            if TIMING.search(name):
                timings.append(dict(key=name, v70=x, v69=y, ratio=x/y if y else None))
                continue
            if math.isnan(x) and math.isnan(y):
                continue
            rel = abs(x-y)/max(abs(y), 1e-300) if x != y else 0.
            values.append(dict(key=name, v70=x, v69=y, rel=rel))
        values.sort(key=lambda r: -r["rel"])
        out[f69.name] = dict(numeric_leaves=len(values), exact=sum(r["rel"] == 0. for r in values),
                             max_rel=values[0]["rel"] if values else 0., largest=values[:12], nonnumeric_mismatch=mismatched,
                             keys_in_one_only=only, timings=timings)
    # Units: LabServer69 kept only the logs (UNIT lines); the 70 report carries the same timings plus values.
    for scene in SCENES:
        log = ref/f"units_{scene}.log"
        rep = dev/f"test_units_{scene}.json"
        if log.exists() and rep.exists():
            r70 = json.loads(rep.read_text())
            rows = []
            for line in log.read_text().splitlines():
                m = re.match(r"UNIT (\w+) (\w+) (\d+) ([\d.]+)", line)
                if m:
                    k = f"{m[2]}_{m[3]}"
                    rows.append(dict(key=k, v70=r70[k]["seconds"], v69=float(m[4]), ratio=r70[k]["seconds"]/float(m[4])))
            out[f"units_{scene}"] = dict(timings=rows, paired_counts_equal=r70.get("paired_counts_equal"))
    save(dev/"check70_compare.json", out)
    for k, v in out.items():
        print(k, {x: v[x] for x in ("numeric_leaves", "exact", "max_rel") if x in v},
              [(t["key"], round(t["ratio"], 3)) for t in v.get("timings", []) if t.get("ratio")][:8], flush=True)


if __name__ == "__main__":
    mode, dev = sys.argv[1], Path(sys.argv[2])
    dev.mkdir(parents=True, exist_ok=True)
    if mode == "env":
        env(dev)
    elif mode == "banks":
        banks(dev, Path(sys.argv[3]))
    elif mode == "compare":
        compare(dev, Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
    print("CHECK70_OK", mode, flush=True)
