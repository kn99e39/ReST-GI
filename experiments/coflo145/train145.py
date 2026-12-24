"""Training of one arm: python train145.py --records DIR --out DIR --arm A|Z|L --seed S --steps N

The schedule, the loss (Eq. 20 on S E) and the optimiser are those of coflo.training.global_training; every arm sees the
same records in the same order with the same patch draws."""
import argparse, json, math, time
from pathlib import Path
import lib145 as B
from lib145 import torch

ap = argparse.ArgumentParser()
ap.add_argument("--records", required=True); ap.add_argument("--out", required=True); ap.add_argument("--arm", required=True, choices=("A", "Z", "L"))
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--chunk", type=int, default=48); ap.add_argument("--per-record", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr-final", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=500); ap.add_argument("--clip", type=float, default=10.)
ap.add_argument("--val-every", type=int, default=2000)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
name = f"{a.arm}_{a.seed}"
if (out / f"{name}.pt").exists():
    raise SystemExit(0)
room = B.Room()
train = sorted((Path(a.records) / "train").glob("*.pt")); val = sorted((Path(a.records) / "val").glob("*.pt"))
read = lambda p: B.Unit(room, torch.load(p, map_location="cpu", weights_only=False))
gen = torch.Generator().manual_seed(a.seed); torch.manual_seed(a.seed)
net = B.model(a.arm).to("cuda").train()
u = read(train[0])
with torch.no_grad():                                   # output scale: the flux of the first record's first patches
    p = torch.arange(64, device="cuda")
    e = B.SCALE * B.respond(room, B.incident(a.arm, net, u, p), p)
    net.log_scale.add_(math.log(float(u.target[p].float().sum()) / float(e.sum()))); net.scale_ready.fill_(True)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)


def rate(k):
    if k < a.warmup:
        return a.lr * (k + 1) / a.warmup
    return a.lr_final + .5 * (a.lr - a.lr_final) * (1 + math.cos(math.pi * (k - a.warmup) / max(1, a.steps - a.warmup)))


@torch.no_grad()
def validate():
    res = []
    for path in val:
        v = read(path)
        res.append(sum(float(B.loss(a.arm, net, room, v, p)) * len(p) for p in torch.arange(v.local.P, device="cuda").split(48)) / v.local.P)
        del v
    return res


history, order, t0, step = [], [], time.time(), 0
while step < a.steps:
    if not order:
        order = torch.randperm(len(train), generator=gen).tolist()
    t1 = time.time()
    u = None
    u = read(train[order.pop(0)])
    load = time.time() - t1
    for _ in range(a.per_record):
        if step >= a.steps:
            break
        for g in opt.param_groups:
            g["lr"] = rate(step)
        patches = torch.randperm(u.local.P, generator=gen)[:a.chunk].to("cuda")
        l = B.loss(a.arm, net, room, u, patches)
        opt.zero_grad(set_to_none=True); l.backward()
        n = float(torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip))
        opt.step()
        if step % 50 == 0:
            history.append(dict(step=step, loss=float(l.detach()), grad=n, seconds=time.time() - t0, load=load))
        step += 1
        if step % a.val_every == 0 or step == a.steps:
            last = [h["loss"] for h in history if "loss" in h][-20:]
            history.append(dict(step=step, val=validate(), seconds=time.time() - t0))
            print(name, json.dumps(history[-1]), "train", round(sum(last) / len(last), 4), flush=True)
torch.save(dict(state=net.state_dict(), config=net.config, arm=a.arm, args=vars(a), parameters=sum(p.numel() for p in net.parameters())), out / f"{name}.pt")
(out / f"{name}.json").write_text(json.dumps(history))
