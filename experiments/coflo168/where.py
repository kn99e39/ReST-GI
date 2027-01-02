"""where.py GENERATOR.pt OUT.json: worklog 168: LR3 with the sofa moving, 4 samples, the renderer as it is by default: where the time of a build goes below the steps that the renderer itself reports. Chosen methods
are wrapped: the device is waited for before and after each call and the time between counted (inclusive of what the method calls). So a wrapped run is slower than a frame (nothing overlaps any more) and says where work
is, not what a frame costs; the frame without wrapping is measured first."""
import json, sys
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo140c"]
from scene import *                                                     # noqa: F401,F403  (first)
import generators as G
from collections import defaultdict
from coflo.transport import compose as K, cluster_relation as CR, link_coupling as LC, exposure as EX, kept_factors as KF, direct_source as DS, kept_rays as KR, standing_light as SL, delta_chains as DC, split_states as SS, coupling_kernel as CK
from coflo.physical import scene_kernel as SK
from coflo.rendering import first_hit as FH
s = Scene("lr3").compile(); s.place({}); model = G.load(sys.argv[1])[0].requires_grad_(False); wait, now = torch.cuda.synchronize, time.perf_counter
r = FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), clusters=True, reconstructor=None)
move = lambda k: s.place({"sofa": ([0, 0, -.01 * (1 + k % 12)], 0.)}, mitsuba=False)
for k in range(80): move(k); r.update()
t, laps = [], []
for k in range(40):
    wait(); a = now(); move(k); sec = r.update(); r.image(4, 100 + k); wait(); t.append(1e3 * (now() - a)); laps.append(dict(sec))
plain = dict(frame=float(np.median(t[4:])), steps={q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 2) for q in laps[-1]}); say("as it is", plain)
spent, calls, depth = defaultdict(float), defaultdict(int), []
def wrapped(owner, name, label):
    f = getattr(owner, name)
    def g(*a, **k):
        wait(); t0 = now(); depth.append(label)
        try: return f(*a, **k)
        finally: wait(); depth.pop(); spent[label] += now() - t0; calls[label] += 1
    setattr(owner, name, g)
for owner, names, tag in ((SK.KernelScene, ("follow", "_read_poses", "_divide", "_place"), "scene"), (CR.ClusterRelation, ("ahead", "update", "_begin", "_move", "_send", "_gather", "settle", "_views", "shares", "_uncovered", "_stand"), "relation"),
                          (EX.Exposure if hasattr(EX, "Exposure") else None, ("update",), "cover"), (LC.LinkCoupling, ("update", "apply", "patch_geometry", "form_factors"), "coupling"),
                          (KF.KeptFactors, ("follow", "incident", "_ask", "_renew", "_numbers"), "factors"), (DS.DirectSource, ("ahead", "blank"), "source"), (KR.KeptRays, ("start", "_put", "_enough", "follow"), "kept rays"),
                          (SL.StandingLight, ("follow", "give"), "standing"), (DC.DeltaChains, ("trace", "settle"), "chains"), (SS.SplitResponse, ("respond",), "response"), (FH.FirstHitRenderer, ("_follow", "_stand_there", "_composed", "image"), "renderer")):
    for n in names:
        if owner is not None and hasattr(owner, n): wrapped(owner, n, f"{tag}.{n}")
for n in ("_respond", "_couple", "_first_response", "_source_of"):
    if hasattr(K, n): wrapped(K, n, f"compose.{n}")
place_ms = []
for k in range(40):
    wait(); a = now(); move(k); wait(); place_ms.append(1e3 * (now() - a)); r.update(); r.image(4, 300 + k)
    if k == 3: spent.clear(); calls.clear()
n = 36; rows = sorted(((1e3 * v / n, calls[q] / n, q) for q, v in spent.items()), reverse=True)
for ms, c, q in rows: print(f"{ms:7.2f} ms a frame  {c:5.1f} calls  {q}", flush=True)
say("the edit alone (place)", float(np.median(place_ms[4:])), "ms")
json.dump(dict(plain=plain, place=float(np.median(place_ms[4:])), wrapped=[dict(ms=ms, calls=c, what=q) for ms, c, q in rows]), open(sys.argv[2], "w"), indent=1); sys.stdout.flush(); os._exit(0)
