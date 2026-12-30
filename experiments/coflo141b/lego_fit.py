"""lego_fit.py FOLDER KAPPA: the atlas charts of the Lego scene's meshes (FOLDER/spec_<k>.pkl of experiments/coflo159: both exceptions away) cut with the averaging length held to a part's radius (tree_fit), a process a mesh, on the CPU."""
import dataclasses, multiprocessing as mp, os, pickle, sys, time


def one(k):
    import torch
    from coflo.geometry.atlas import AtlasChart
    torch.set_num_threads(1); spec, reference = pickle.load(open(f"{sys.argv[1]}/spec_{k}.pkl", "rb")); t = time.time()
    c = AtlasChart(spec.mesh, reference, spec.patch_size, spec.two_sided, "cpu", options=dataclasses.replace(spec.atlas, line_fit=float(sys.argv[2]))); torch.save(c, f"{sys.argv[1]}/part_{k}"); os.replace(f"{sys.argv[1]}/part_{k}", f"{sys.argv[1]}/chart_{k}.pt")
    return k, spec.shape_id, int(c.NP), c.triangles, time.time() - t


if __name__ == "__main__":
    ks = sorted((int(f[5:-4]) for f in os.listdir(sys.argv[1]) if f.startswith("spec_")), key=lambda k: -os.path.getsize(f"{sys.argv[1]}/spec_{k}.pkl"))
    with mp.get_context("spawn").Pool(6) as pool:
        for r in pool.imap_unordered(one, [k for k in ks if not os.path.exists(f"{sys.argv[1]}/chart_{k}.pt")], chunksize=1): print("%d %s %d patches of %d triangles, %.0f s" % r, flush=True)
    print("done", flush=True)
