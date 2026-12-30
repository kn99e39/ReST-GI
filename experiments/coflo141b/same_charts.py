"""same_charts.py KEPT.pt [WORKERS]: every atlas chart of a kept carrier made again by the code on the path with its default options, and compared tensor by tensor with the chart that is kept. Nothing is written."""
import dataclasses, io, multiprocessing as mp, pickle, sys, time


def cut(job):
    import torch
    from coflo.geometry.atlas import AtlasChart
    i, mesh, rest, size, two, options = job; torch.set_num_threads(1)
    c = AtlasChart(pickle.loads(mesh), rest, size, two, None, options=options); b = io.BytesIO(); torch.save(c, b)
    return i, b.getvalue()


def main():
    import torch
    from coflo.geometry import surfaces
    from coflo.geometry.atlas import AtlasOptions
    t0 = time.time(); old = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["carrier"]; jobs = []; names = [f.name for f in dataclasses.fields(AtlasOptions) if f.name != "line_fit"]
    for i, s in enumerate(old.specs):
        if s.kind == "mesh" and s.partition == "atlas":
            o = AtlasOptions(**{n: getattr(s.atlas, n) for n in names}) if s.atlas else AtlasOptions()
            jobs.append((i, pickle.dumps(s.mesh), (surfaces._stretch(s.to_world) if s.frame == "object" else torch.tensor(s.to_world, dtype=torch.float64).view(4, 4)).cpu(), s.patch_size, s.two_sided, o))
    jobs.sort(key=lambda j: -len(j[1])); bad, compared, patches = [], 0, 0
    with mp.get_context("spawn").Pool(min(int(sys.argv[2]) if len(sys.argv) > 2 else 12, len(jobs))) as pool:
        for i, b in pool.imap_unordered(cut, jobs):
            new = torch.load(io.BytesIO(b), map_location="cpu", weights_only=False); kept = old._charts[i][0]; patches += len(new.patch_area)
            for k, v in vars(kept).items():
                if torch.is_tensor(v):
                    w = getattr(new, k, None); compared += 1
                    if not torch.is_tensor(w) or w.shape != v.shape or not torch.equal(w.cpu(), v.cpu()): bad.append((i, k, tuple(v.shape), tuple(w.shape) if torch.is_tensor(w) else None, float((w.double() - v.double()).abs().max()) if torch.is_tensor(w) and w.shape == v.shape and v.numel() else None))
    print(f"{sys.argv[1]}: {len(jobs)} charts, {patches} patches, {compared} tensors compared, {len(bad)} differ, {time.time() - t0:.0f} s", *bad[:8], sep="\n  ", flush=True)


if __name__ == "__main__":
    main()
