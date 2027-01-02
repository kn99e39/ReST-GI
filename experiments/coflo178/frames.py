"""frames.py SCENE OUT.json ARM (BMW27: COFLO178_PRICE=8e-5 for another price than 6e-5): worklog 178: one arm in a process of its own (arms.sh runs several, one after the other, while it holds the GPU lock: what a
renderer leaves behind in a process makes the frames of the next one slower by 8 ms and adds 2.5 GiB to its peak, frames_lr3_one_process.log). The renderer as it is by default with the scene's generator and no
Reconstructor; ARM: <pairs>_<run>:

  dense    the relation's pair tables as they are by default (two tables of P x P numbers; the products with them go through the tensor cores, whose factors have ten bits)
  sparse   clusters=dict(pairs="sparse"): the places that something fills alone
  exact    a control: the dense tables, but the three products F @ x in full float32, as the sparse form makes them (nothing else differs from ``dense``)

What a process leaves in OUT.json (one row an arm) and OUT_<arm>.npz:

  memory   the peak of torch's device memory (allocated, and reserved) after each stage: the renderer made, builds at rest, images, the first edit, the frames; what the pair tables hold
  rest     LR3 and BMW27: the error of the image at rest against path tracing (two halves of 64 samples; debiased blocks with their standard error, as experiments/coflo140c/bench.py and results/bmw_memory/fit.py)
  frames   an object moves at every frame (scenes178.py): the time from the edit to the idle device (place, update(view=), image), the median of 48 frames after 24, at 4 samples and at 1; the steps of an update
           one after the other (update() without a view); the steps that differ by themselves: shares() (the table or the places filled) and the generator's tokens (three products), medians of 20; how many
           patches had their learned factors made again at each build (the selective update: KeptFactors)
  images   three arrangements, 8 x 16 samples each with the same random numbers in every arm, no Reconstructor, with the path-traced reference where one is on this PC
  failure  an arm that runs out of memory says where, what torch held (memory_summary, in OUT_<arm>_memory.txt) and the largest tensors of the renderer at that moment"""
import gc, json, sys, time, traceback
from pathlib import Path
from scenes178 import load, free
name, out = sys.argv[1], Path(sys.argv[2])
ARM = sys.argv[3]
L = load(name)
import numpy as np, torch
from coflo.transport.cluster_relation import Pairs
wait, now, GIB = torch.cuda.synchronize, time.perf_counter, 2 ** 30
W, H = L.adapter.resolution
P = int(L.carrier.NP)
AT = (0, 16, 32) if L.period == 48 else (0, 5, 9)
WARM, FRAMES, IMAGES, SPP = (8, 36, 4, 16) if name == "bmw27" else (24, 48, 8, 16)
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.1f}]", *a, f"| torch {torch.cuda.memory_allocated() / GIB:.2f} GiB now, {torch.cuda.max_memory_allocated() / GIB:.2f} at most, {torch.cuda.max_memory_reserved() / GIB:.2f} reserved at most", flush=True)


def med(f, n=20):
    t = []
    for _ in range(n + 3):
        wait(); a = now(); f(); wait(); t.append(1e3 * (now() - a))
    return round(float(np.median(t[3:])), 3)


def held(root, most=14):
    """The largest tensors on the device that can be reached from an object, by the names that lead to them: [(MB, name, shape, type)]."""
    seen, found, stack = set(), {}, [("r", root, 0)]
    if root is None:                                                    # (no renderer yet: every tensor that is alive, without a name)
        stack = [("?", x, 7) for x in gc.get_objects() if torch.is_tensor(x)]
    while stack:
        path, x, depth = stack.pop()
        if torch.is_tensor(x):
            if x.is_cuda:
                key = x.untyped_storage().data_ptr()
                size = x.untyped_storage().nbytes()
                if key not in found or len(path) < len(found[key][1]):
                    found[key] = (size, path, tuple(x.shape), str(x.dtype).replace("torch.", ""))
            continue
        if id(x) in seen or depth > 6 or isinstance(x, (str, bytes, int, float, bool, type(None), np.ndarray)):
            continue
        seen.add(id(x))
        if isinstance(x, dict):
            stack += [(f"{path}[{k!r}]"[:120], v, depth + 1) for k, v in list(x.items())[:4096]]
        elif isinstance(x, (list, tuple, set)):
            stack += [(f"{path}[{i}]", v, depth + 1) for i, v in enumerate(list(x)[:4096])]
        elif isinstance(x, torch.nn.Module):
            stack += [(f"{path}.{k}", v, depth + 1) for k, v in list(x.named_parameters()) + list(x.named_buffers())]
        elif hasattr(x, "__dict__") and type(x).__module__.split(".")[0] in ("coflo", "scene", "generators", "three", "ship", "dining", "types", "__main__"):
            stack += [(f"{path}.{k}", v, depth + 1) for k, v in vars(x).items()]
    top = sorted(found.values(), reverse=True)[:most]
    return [dict(mb=round(s / 1e6), name=n, shape=list(shape), type=t) for s, n, shape, t in top], round(sum(v[0] for v in found.values()) / 1e6)


class Exact:
    """The dense table whose products are made in full float32 (the control arm)."""

    def __init__(self, F):
        self.F = F

    def __matmul__(self, x):
        before, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, False
        try:
            return self.F @ x
        finally:
            torch.backends.cuda.matmul.allow_tf32 = before

    def to(self, *a, **k):
        return self


def exactly(coupling):
    form = coupling.form_factors

    def form_factors():
        F, rest = form()
        return Exact(F), rest
    coupling.form_factors = form_factors


def rest_error(r):
    """Against path tracing at rest (LR3, BMW27), in per cent, with its standard error: as results/bmw_memory/fit.py."""
    file = Path(f"C:/Projects/ReST-GI_wt144/results/position_free/data/refs/{name}_rest.npz")
    if name not in ("lr3", "bmw27") or not file.is_file():
        return None
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "ecro_d01b"))
    import stats_b as SB
    z = np.load(file)
    y, on = z["R0"].sum(1), z["surface"]
    half = [(lambda p: (p["L1"] + p["H"]).float().cpu().numpy().reshape(H, W, 3))(r.image(64, 77000 + h, reconstructor=None)[1]) for h in (0, 1)]
    s = SB.debiased(half[0], y[0], half[1], y[1], on)
    return dict(error=100 * float(s["eps"]), standard_error=100 * float(s["se"]), light=100 * float(SB.lum((half[0] + half[1]) / 2)[on].sum() / SB.lum(y.mean(0))[on].sum()), reference=str(file))


rows, kept = (json.loads(out.read_text()) if out.is_file() else []), {}
for k in AT:
    y = L.reference(k)
    if y is not None:
        kept[f"reference_{k}"] = np.asarray(y, np.float32)
for arm in (ARM,):
    way, run = arm.split("_")
    pairs, r, stage = "sparse" if way == "sparse" else "dense", None, "making the renderer"
    L.rest(); free(); torch.cuda.reset_peak_memory_stats()
    row = dict(scene=name, arm=arm, way=way, pairs=pairs, run=int(run), patches=P, price=L.price, before_gib=torch.cuda.memory_allocated() / GIB, peaks={}, fits=True)
    rows = [q for q in rows if q["arm"] != arm] + [row]

    def peak(what):
        wait()
        row["peaks"][what] = dict(allocated=torch.cuda.max_memory_allocated() / GIB, reserved=torch.cuda.max_memory_reserved() / GIB, now=torch.cuda.memory_allocated() / GIB)
        say(arm, what)
        json.dump(rows, open(out, "w"), indent=1)
    try:
        r = L.renderer(pairs)
        rel = r.coupling.rel
        assert rel.pairs == pairs, rel.pairs
        if way == "exact":
            exactly(r.coupling)
        peak("made")
        stage = "builds at rest"
        for _ in range(8):
            r.update()
        F = r.coupling.patch_geometry(*r.local).F
        assert isinstance(F, Pairs) == (pairs == "sparse") and (rel._F is None) == (pairs == "sparse") and isinstance(F, Exact) == (way == "exact")
        rel.settle()
        row.update(links=rel.held, links_standing=rel.stood, entries=rel.count, state_mb=round(r.states.incident().nbytes() / 1e6),
                   tables_mb=round(F.nbytes() / 1e6, 1) if pairs == "sparse" else round(sum(x.numel() * 4 for x in (rel._F, rel._far)) / 1e6, 1), dense_tables_mb=round(8 * P * P / 1e6, 1))
        try:
            row["rest"] = rest_error(r)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:                                          # noqa: BLE001  (a reference of another size: the arm goes on without it)
            row["rest"] = dict(failed=f"{type(e).__name__}: {e}"[:200])
        if pairs == "sparse":
            row.update(places=F.places, places_standing=F.stood)
        peak("rest")
        stage = "images at rest"
        r.image(SPP, 1000)
        peak("image")
        stage = "the first edit"
        L.place(0); r.update()
        peak("first edit")
        stage = "warming"
        k, standing = 0, getattr(r.points, "standing", None)
        while k < WARM or standing is not None and standing.count < standing.passes and k < 400:
            L.place(k); r.update(); r.image(1, 5); k += 1
        row["warm_builds"] = k

        def frame(k, seed, spp):
            L.place(k); r.update(view=dict(spp=spp, seed=seed)); return r.image(spp, seed)[0]
        for spp in (4, 1):
            stage = f"frames at {spp} samples"
            for k in range(24 if name != "bmw27" else 12):
                frame(k, k, spp)
            t = []
            for k in range(FRAMES):
                wait(); a = now(); frame(k, 100 + k, spp); wait(); t.append(1e3 * (now() - a))
            row[f"ms_{spp}"], row[f"ms_{spp}_quarters"], row[f"ms_{spp}_slowest"] = float(np.median(t)), [float(np.percentile(t, q)) for q in (25, 75)], float(np.max(t))
            peak(f"frames {spp}")
        stage = "steps"
        laps = []
        renewed = []
        for k in range(24):
            L.place(k); laps.append(dict(r.update())); renewed.append(int(getattr(r.factors, "renewed", -1)))
        row["renewed_a_build"] = renewed[4:]                            # patches whose learned factors c and a an edit made again (the selective update: KeptFactors)
        row["steps"] = {q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 3) for q in laps[-1]}
        row["renewed"] = r.factors.report() if hasattr(r.factors, "report") else None
        geometry = r.coupling.patch_geometry(*r.local)
        with torch.no_grad():
            before, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, True          # (as KeptFactors asks for the tokens)
            row["tokens_ms"] = med(lambda: getattr(r.factors, "model", r.factors).tokens(geometry))
            x = torch.randn(P, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
            row["product_ms"] = med(lambda: geometry.F @ x)
            torch.backends.cuda.matmul.allow_tf32 = before
        row["shares_ms"] = med(lambda: rel.shares(P))
        rel.settle()
        if pairs == "sparse":
            row.update(places=geometry.F.places, places_standing=geometry.F.stood, tables_mb=round(geometry.F.nbytes() / 1e6, 1))
        peak("steps")
        stage = "images"
        for k in AT:
            L.place(k)
            for _ in range(3):
                r.update()
            kept[f"{arm}_{k}"] = np.mean([r.image(SPP, 1000 + 7 * j)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for j in range(IMAGES)], 0).astype(np.float32)
        np.savez_compressed(out.with_name(f"{out.stem}_{arm}.npz"), **kept)
        peak("images")
    except torch.OutOfMemoryError as e:
        text = str(e)
        at = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__) if "coflo" in f.filename.replace("\\", "/")]
        row.update(fits=False, failed_at=stage, out_of_memory=text.split(". GPU")[0][-70:], torch_says=text[text.find("Of the allocated"):][:170], where=at[-5:], in_use_gib=torch.cuda.memory_allocated() / GIB)
        out.with_name(f"{out.stem}_{arm}_memory.txt").write_text(torch.cuda.memory_summary(), encoding="utf8")
        row["largest"], row["reached_mb"] = held(r)
        e.__traceback__ = None
        del e
        say(arm, "OUT OF MEMORY at", stage, json.dumps({k: row[k] for k in ("out_of_memory", "where", "in_use_gib")}))
    say(arm, json.dumps({k: v for k, v in row.items() if k not in ("peaks", "largest")}))
    json.dump(rows, open(out, "w"), indent=1)
    r = rel = F = geometry = None
    free()
say("OK")
sys.stdout.flush()
import os
os._exit(0)
