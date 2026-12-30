"""lamp_trial.py: the sky's light on the patches of moving shapes, in motion, for ways to judge where it comes from: error of a patch's light against the mean over many seeds, the worst patches, leaps from frame to frame, and the time of a frame"""
import sys; sys.path.insert(0, "C:/Projects/ReST-GI_wt150b/experiments/coflo155a")
from default import made, to
import numpy as np, torch, os, time
from coflo.transport import compose as Co, sky_map as SM
from coflo.physical.cuda_kernel import on_host
room, r = made("default"); car, sky = r.carrier, r.points.sky; moves = torch.nonzero(torch.as_tensor(r.points.standing.moves).to("cuda").bool())[:, 0] if hasattr(r.points.standing, "moves") else None; print(len(moves), "patches move;", sky.light.fields, "fields", flush=True)
tap, src = {}, Co._source_of
def tapped(*a, **k): x = src(*a, **k); tap["m"] = x.moments.view(car.NP, car.NB, 5, 3)[moves, :, 0].double().sum((1, 2)); return x
Co._source_of = tapped; look, hist, calls = SM.SkyMap._look, {}, [0]
def way(name, share, half):
    """share: of a new judgement in the running one; half: the present one and the running one count alike"""
    def _look(self, some, per, kinds=SM.ALL):
        if per != self.again: hist.clear(); return look(self, some, per, kinds)
        run, scene, fields = self.points.program, self.points.scene, self.light.fields; calls[0] += 1; part = some.contiguous(); weight = torch.empty((len(part), fields), dtype=torch.float32, device=some.device)
        SM.ray_kernel(run, "looking")(weight.numel(), scene.given(run), self.light.given(run), self.points.asked(part, 1), per, self.open, 20151 + calls[0], kinds, weight); key = part.long()
        old = hist.get("w"); 
        if old is None: old = hist["w"] = torch.zeros((self.P, fields), device=some.device); fresh = True
        else: fresh = False
        old[key] = weight if fresh else (1 - share) * old[key] + share * weight; w = old[key]
        if half: w = .5 * w / w.sum(1, keepdim=True).clamp_min(1e-30) + .5 * weight / weight.sum(1, keepdim=True).clamp_min(1e-30)
        sums = torch.cumsum(w, 1, dtype=torch.float64); total = sums[:, -1:]; self.view[key] = torch.where(total > 0, sums / total.clamp_min(1e-300), self._any).float()
    return _look
F = tuple(range(2, 48, 4)); truth = {}; sky.again, sky.look = 64, 64
for k in F:
    to(room, k, 48); v = 0
    for j in range(32): r.seed = 100 + j; r.update(); v = v + tap["m"] / 32
    truth[k] = v
r.seed = 0; T = torch.stack([truth[k] for k in F]); on = T > .02 * T.max(1, keepdim=True).values
for name, look_, fixed in (("before: 4 rays, the same at every build", 4, True), ("4 rays, others at every build", 4, False), ("now: 4 rays and what was found before", 64, False)):
    sky.again, sky.look = 4, look_; e = []; flash = []
    for turn in range(6):
        got = {}
        for k in range(48):
            to(room, k, 48)
            if fixed: sky._looks = -1
            r.update(); got[k] = tap["m"].clone()
        if turn: e.append(((torch.stack([got[k] for k in F]) - T) / T.clamp_min(1e-9))[on]); 
    q = torch.cat(e).abs(); print(f"{name:42s} rms {100 * float(q.square().mean().sqrt()):6.1f} %, median {100 * float(q.median()):.1f}, 99 % {100 * float(q.quantile(.99)):.0f}, 99.9 % {100 * float(q.quantile(.999)):.0f}, largest {100 * float(q.max()):.0f}; off by more than 25 %: {1e3 * float((q > .25).double().mean()):.2f} of 1,000 ({len(q)} in all)", flush=True)
os._exit(0)
