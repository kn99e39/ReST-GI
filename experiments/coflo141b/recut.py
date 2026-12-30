"""recut.py SOURCE.pt OUT.pt LINE_PIECE LINE_EDGE [WORKERS]: a kept carrier cut again with other values of the atlas's two exceptions (coflo.geometry.atlas.AtlasOptions: smooth pieces of surface below line_piece patch areas are not cut,
triangles with an edge longer than line_edge patch sizes are not split; "inf": none is too long), everything else as it was: the same meshes, patch sizes and frames. One process a mesh."""
import dataclasses, io, multiprocessing as mp, os, pickle, sys, time


def cut(job):
    import torch
    from coflo.geometry.atlas import AtlasChart
    i, mesh, rest, size, two, options = job; torch.set_num_threads(1); t = time.time()
    c = AtlasChart(pickle.loads(mesh), rest, size, two, None, options=options); b = io.BytesIO(); torch.save(c, b)
    return i, b.getvalue(), time.time() - t


def main():
    import coflo, torch                                                 # noqa: F401
    from coflo.geometry import surfaces
    from coflo.geometry.atlas import AtlasOptions
    source, out, piece, edge = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); workers = int(sys.argv[5]) if len(sys.argv) > 5 else 12; t0 = time.time(); more = dict(line_fit=float(os.environ["LINE_FIT"])) if "LINE_FIT" in os.environ else {}
    old = torch.load(source, map_location="cuda", weights_only=False)["carrier"]; specs, jobs = [], []
    for i, s in enumerate(old.specs):
        if s.kind == "mesh" and s.partition == "atlas":
            s = dataclasses.replace(s, atlas=dataclasses.replace(s.atlas or AtlasOptions(), line_piece=piece, line_edge=edge, **more))
            jobs.append((i, pickle.dumps(s.mesh), (surfaces._stretch(s.to_world) if s.frame == "object" else torch.tensor(s.to_world, dtype=torch.float64).view(4, 4)).cpu(), s.patch_size, s.two_sided, s.atlas))
        specs.append(s)
    jobs.sort(key=lambda j: -len(j[1])); got = {}
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for i, b, sec in pool.imap_unordered(cut, jobs):
            c = torch.load(io.BytesIO(b), map_location="cuda", weights_only=False); c.device, c.elements = torch.device("cuda"), 1 << 22; got[id(specs[i].mesh)] = c
    made = surfaces.AtlasChart

    class Kind(type):
        def __instancecheck__(cls, x): return isinstance(x, made)

    class Kept(metaclass=Kind):
        def __new__(cls, mesh, *a, **k): return got[id(mesh)]
    surfaces.AtlasChart = Kept
    try: new = surfaces.SurfaceCarrier(specs, device="cuda")
    finally: surfaces.AtlasChart = made
    assert float((new.patch_area.sum() / old.patch_area.sum() - 1).abs()) < 1e-9, "the area of the surface changed"
    torch.save(dict(carrier=new, what=dict(source=source, line_piece=piece, line_edge=edge, **more)), out)
    small = lambda c: sum(int((c._charts[i][0].patch_area < .05 * c._charts[i][0].patch_size ** 2).sum()) for i in c._charts)
    print(f"{out}: line_piece {piece:g}, line_edge {edge:g} {more or '-'}: patches {old.NP} -> {new.NP}, below a twentieth of the nominal area {small(old)} -> {small(new)}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
