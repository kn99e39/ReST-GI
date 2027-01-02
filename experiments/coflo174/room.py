"""room.py: worklog 174: the relation of the room of tests/test_coflo_cluster_relation.py by the code of COFLO174_ROOT: the digest that tests/test_coflo_relation_samples.py records for the code before the
arguments (run with COFLO174_ROOT at a copy of eba26ba3), and, where the relation takes the arguments, what the finer sets change there."""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import first, hashlib, inspect, tempfile, torch
from tests.test_coflo_cluster_relation import room
from coflo.physical.scene_kernel import KernelScene
from coflo.transport.cluster_relation import ClusterRelation
from coflo.transport.exposure import scene_exposure


def digest(rel):
    links = rel.links[:rel.held]
    links = links[torch.argsort(links[:, 0].long() * rel.clusters.N + links[:, 1].long())][:, :7]
    h = hashlib.sha256()
    for x in (links, rel.data[:rel.count], rel.fans[:rel.count], rel.clear, rel.used, rel.laid[rel.used[0, :rel.P]]):
        h.update(x.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


with tempfile.TemporaryDirectory() as folder:
    adapter, car = room(folder)
    make = lambda **k: ClusterRelation(KernelScene(adapter, car), car, exposure=scene_exposure(adapter, car), **k)
    rel = make(); F = rel.shares(rel.P).sum(1).clone()
    print(torch.cuda.get_device_name(), "| patches", rel.P, "links", rel.held, "entries", rel.count, "| digest", digest(rel), flush=True)
    if "segments" in inspect.signature(ClusterRelation.__init__).parameters:
        keyed = lambda r: {(int(a), int(b), int(c)): k for k, (a, b, c) in enumerate(r.links[:r.held, :3].cpu().numpy())}         # {(receiver, sender, direction): row}
        mine, base, sets = keyed(rel), rel.segment_counts(), {}
        for k in (dict(segments=32), dict(segments=64), dict(segments=128), dict(segments=256), dict(rays=64), dict(rays=256), dict(segments=256, partial=True)):
            r = make(**k); G = r.shares(r.P).sum(1); c = r.segment_counts(); theirs = keyed(r)
            rows = torch.tensor([(mine[q], theirs[q]) for q in mine if q in theirs], device="cuda")
            same = bool(torch.equal(base[rows[:, 0]][:, :, 0], c[rows[:, 1]][:, :, 0]))                                           # the first sixteen segments of every link of the default say what the default's say
            within = []                                                                                                           # .. and every coarser set that was built is within this one, level by level
            for n, (other, d) in sets.items():
                if k.get("partial") or n >= k.get("segments", 16): continue
                both = torch.tensor([(other[q], theirs[q]) for q in other if q in theirs], device="cuda")
                within.append((n, len(both) == len(other) and bool(torch.equal(d[both[:, 0]], c[both[:, 1]][:, :, :d.shape[2]]))))
            if "segments" in k and not k.get("partial"): sets[k["segments"]] = (theirs, c)
            print(k, "links", r.held, "entries", r.count, "| filled directions against the default: mean", float((F - G).abs().mean()), "largest", float((F - G).abs().max()), "| sum", float(G.mean()), "default", float(F.mean()),
                  "| links that pass none of the first sixteen", int((c[:, 1, 0] == 0).sum()), "| links of the default among them", len(rows), "of", len(mine), "| their first sixteen as the default's:", same,
                  "| the coarser sets within:", within, flush=True)
            del r
sys.stdout.flush(); os._exit(0)
