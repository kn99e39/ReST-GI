"""held.py SCENE OUT.npz: worklog 180 (A7): the generator of a Spaceship scene (worklog 140E, results/coflo140e/trained/<scene>_many_1.pt) on its 8 held records (results/coflo140e/from69/light/<scene>/held, two
halves each): per patch the flux of S E that it predicts (of E on the canopy's boundary) and the two halves of the target, as train.py's check takes them (experiments/coflo140e/train.py, errors), and what the
patches are: surface, whether it moves with the ship, is a pillar, a chain surface, the canopy's boundary, its area, whether its state is flat. GPU: one renderer, 8 placements."""
import json, os, sys
E = "C:/Projects/ReST-GI/experiments/coflo140e"; sys.path[:0] = [E]
os.environ.setdefault("SHIPS_KEPT", "C:/Projects/ReST-GI/results/coflo140e/kept")
from ships import *                                                     # noqa: F401,F403  (first)
import importlib.util
_spec = importlib.util.spec_from_file_location("train140e", E + "/train.py"); TR = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(TR)     # (ships.py puts another folder with a train.py in front)
from coflo.training import global_training as GT
which, out = sys.argv[1], sys.argv[2]
torch.cuda.set_per_process_memory_fraction(.85)
ship, r, depth = opened(which); car = ship.carrier; P = car.NP
model, meta = GT.load(f"C:/Projects/ReST-GI/results/coflo140e/trained/{which}_many_1.pt"); say("weights", meta.get("held"), "| patches", P, "| depth", depth)
chain = torch.zeros(len(car.specs), dtype=torch.bool, device="cuda") if r.chains is None else r.chains.surfaces.bool().cuda()
held = TR.Records(ship, r, "C:/Projects/ReST-GI/results/coflo140e/from69/light", "held", 8)
sur = car.patch_surface[:P].long(); named = lambda f: torch.tensor([f(x.shape_id) for x in car.specs], device="cuda")[sur]
moves, pillar, border = named(lambda n: n in ship.moving), named(lambda n: n.startswith("Pillar_")), ship.clear[:P]
X, A, B, V = [], [], [], []
with torch.no_grad():
    for i in range(8):
        rec = held.load(i); x = torch.cat([v for v, _ in (y for _, y in GT.predict_bins(model, rec, ship.operators, places=True))]).double().sum(1); a, b = rec.halves.double().sum(2)
        X.append(x.cpu().numpy()); A.append(a.cpu().numpy()); B.append(b.cpu().numpy()); V.append(rec.info["v"])
        off = lambda on: math.sqrt(max(float(((x - a)[on] * (x - b)[on]).sum()), 0.) / float((a[on] * b[on]).sum()))
        say(i, "all", round(off(~border), 4), "read", round(off(moves & ~border & ~chain[sur]), 4), "stand", round(off(~moves & ~pillar), 4))
flat = torch.zeros(P, dtype=torch.bool, device="cuda"); flat[r.states.split.flat_patches] = True
np.savez(out, x=np.stack(X), a=np.stack(A), b=np.stack(B), v=np.array(V), surface=sur.cpu().numpy(), names=np.array([s.shape_id for s in car.specs]), moves=moves.cpu().numpy(), pillar=pillar.cpu().numpy(),
         border=border.cpu().numpy(), chain=chain[sur].cpu().numpy(), area=car.patch_area[:P].cpu().numpy(), flat=flat.cpu().numpy(), held_error=json.dumps(meta.get("held")))
say("end"); sys.stdout.flush(); os._exit(0)
