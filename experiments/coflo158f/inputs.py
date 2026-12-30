"""inputs.py SCENE OUT.pt: covered parts and form factors of a scene at the pose where its renderer starts (lr3, dining, original, pillars, floor), by the code on the path"""
import os, sys
which, out = sys.argv[1:3]
if which == "dining":
    import default as D, torch
    from frame import to
    room, r = D.made("default"); to(room, 0, 48); room.adapter.catch_up(); a, c = room.adapter, room.carrier
else:
    sys.path[:0] = ["C:/Projects/ReST-GI/results/spaceship/three"]
    import three as T, torch, mitsuba as mi
    S = T.scenes
    if which == "lr3":
        P = S.protocol(S.ROOT / "experiments/coflo140/atlas_lr3.json"); w = torch.load("C:/Projects/ReST-GI/results/coflo140d/kept/lr3/lr3_carrier.pt", map_location="cpu", weights_only=False)["what"]; P.update(out="C:/Projects/ReST-GI/results/coflo140d/kept/lr3", surface_budget=None, sizes=dict(zip(w["shapes"], w["sizes"]))); print(P["mesh"], w["mesh"], flush=True); a = S.adapter(P, mi); c = S.kept_carrier(P, a, lambda: sys.exit("no carrier"))
    else: s = T.Three(which); s.place(T.S.path_of(0), mitsuba=True); a, c = s.adapter, s.carrier
import coflo
from coflo.physical.scene_kernel import KernelScene
from coflo.transport.cluster_relation import ClusterRelation
from coflo.transport.exposure import scene_exposure
import time
k = KernelScene(a, c); t = time.time(); closed = int(k.closed.sum()) if hasattr(k, "closed") else -1; t = time.time() - t; ex = scene_exposure(a, c, scene=k); rel = ClusterRelation(k, c, exposure=ex)
F = rel.shares(c.NP); torch.save(dict(F=F.cpu(), exposed=ex.exposed.cpu(), surface=c.patch_surface.cpu(), names=[s.shape_id for s in c.specs]), out)
print(which, c.NP, "patches, code of", os.path.dirname(coflo.__file__), "| closed shapes", closed, "of", len(k.shape_ids), "found in %.2f s" % t, "| covered patches", int((ex.exposed < 1).sum())); sys.stdout.flush(); os._exit(0)
