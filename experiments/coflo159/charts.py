"""charts.py: the atlas charts of the Lego scene by the partition in force (worklog 141B: no border follows a mesh edge), a mesh a process, on the CPU, about 20 minutes for the yellow parts, kept in COFLO159_KEPT/charts (specs.py puts there what each is made from)."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
KEPT = Path(os.environ.get("COFLO159_KEPT", "C:/Projects/ReST-GI/results/lego/kept_141b")); OUT = KEPT / "charts"


def one(k):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "2"
    import pickle, torch
    torch.set_num_threads(2); sys.path.insert(0, str(Path(__file__).resolve().parents[2])); from coflo.geometry import surfaces
    spec, reference = pickle.load(open(OUT / f"spec_{k}.pkl", "rb")); t = time.time()
    c = surfaces.AtlasChart(spec.mesh, reference, spec.patch_size, two_sided=spec.two_sided, device="cpu", options=spec.atlas)
    torch.save(c, OUT / f"chart_{k}.part"); os.replace(OUT / f"chart_{k}.part", OUT / f"chart_{k}.pt")
    return k, spec.shape_id, c.NP, c.pieces, c.triangles, time.time() - t


if __name__ == "__main__":
    specs = sorted(((p.stat().st_size, int(p.stem.split("_")[1])) for p in OUT.glob("spec_*.pkl")), reverse=True); t = time.time()
    with ProcessPoolExecutor(4) as pool:
        for f in as_completed([pool.submit(one, k) for _, k in specs if not (OUT / f"chart_{k}.pt").exists()]):
            k, name, NP, pieces, triangles, s = f.result(); print(f"[{time.time() - t:6.0f}] {name:13s} {NP:6d} patches, {pieces} pieces of {triangles} triangles, {s:.0f} s", flush=True)
    print("done", flush=True)
