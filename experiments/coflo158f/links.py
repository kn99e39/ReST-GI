"""links.py SCENE OUT.pt: the links of a scene's relation at two poses, sorted, to compare two versions of the code bit by bit; and how many segments are shorter than a ray can be"""
import os, sys
sys.path[:0] = ["C:/Projects/ReST-GI/results/spaceship/three"]
import three as T, torch, coflo
from coflo.physical.scene_kernel import KernelScene
from coflo.transport.cluster_relation import ClusterRelation
from coflo.transport.exposure import scene_exposure
s = T.Three(sys.argv[1]); s.place(T.S.path_of(0), mitsuba=True); k = KernelScene(s.adapter, s.carrier); ex = scene_exposure(s.adapter, s.carrier, scene=k); rel = ClusterRelation(k, s.carrier, exposure=ex); out = []
for f in (0, 5, 11):
    s.place(T.S.path_of(f)); k.follow(); rel.update(); L = rel.links[:rel.held].clone(); at = torch.argsort(L[:, 0].long() << 32 | L[:, 1].long()); L = L[at]
    for c in (3, 2): L = L[torch.argsort(L[:, c].long() & 0xffffffff, stable=True)]
    L = L[torch.argsort(L[:, 0].long() << 32 | L[:, 1].long(), stable=True)]; out.append(L[:, [0, 1, 2, 3, 4, 5, 6]].cpu())
torch.save(out, sys.argv[2]); print(sys.argv[1], [len(x) for x in out], os.path.dirname(coflo.__file__)); sys.stdout.flush(); os._exit(0)
