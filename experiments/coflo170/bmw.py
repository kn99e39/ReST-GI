"""bmw.py OUT ARM..: worklog 170: BMW27 (17,757 patches; scene, carrier and responses as results/bmw_memory/held.py loads them), the responses alone: nothing is composed, no renderer is made. What the states would
hold under a price and under a budget: floats of an incident and an outgoing state, lobed patches, the parts, by material, and what the budget found (its price, what it dealt out among equal patches).

  ARM   price=P | budget=N | budget=F@P (F times the floats that the price P holds) | fits=GB,slope=BYTES (the budget that leaves GB of the card's memory, see below) ; holds=H
  OUT   OUT.json (a row an arm), OUT_<arm>.npy (the numbers every patch holds)

The chain surfaces are not known without a renderer: as in held.py no patch is taken for unseen (the scene is the one without glass)."""
import json, os, sys, time
ROOT = os.environ["COFLO170_ROOT"]; M = "C:/Projects/ReST-GI"; sys.path.insert(0, ROOT)
import coflo
assert os.path.abspath(coflo.__file__).lower().startswith(os.path.abspath(ROOT).lower()), coflo.__file__
print("coflo:", coflo.__file__, flush=True)
os.environ.update(COFLO140C_DEVICE=".75", COFLO140C_KEPT=M + "/results/coflo140d/kept", COFLO140_BMW27=M + "/results/coflo140a/from69/scenes_bmw27/scene_bmw27_noglass.xml")
sys.path[1:1] = [ROOT + "/experiments/coflo140c", ROOT + "/experiments/coflo140"]
from scene import *                                                     # noqa: F403  (first)
assert os.path.abspath(coflo.__file__).lower().startswith(os.path.abspath(ROOT).lower()) and sys.modules["coflo"] is coflo
from coflo.transport.split_states import SplitResponse
out, arms = sys.argv[1], sys.argv[2:]
scene = Scene("bmw27"); scene.compile(); car = scene.carrier; n = int(car.NP); area = car.patch_area.double(); counted, rows = {}, json.load(open(out + ".json")) if os.path.exists(out + ".json") else []
group = scene.groups.patch_group if hasattr(scene.groups, "patch_group") else None


def made(**how):
    t = time.time(); R = SplitResponse(car, scene.operators, scene.spatial, **how); return R, time.time() - t


for arm in arms:
    if any(row["arm"] == arm for row in rows): continue
    how = dict(a.split("=") for a in arm.split(",")); settings = {}
    if "budget" in how and "@" in how["budget"]:
        share, at = how["budget"].split("@")
        if float(at) not in counted:
            R, _ = made(price=float(at)); counted[float(at)] = R.split.held(); del R; torch.cuda.empty_cache()
        settings["budget"] = int(float(share) * counted[float(at)])
    elif "budget" in how: settings["budget"] = int(float(how["budget"]))
    elif "fits" in how:                                                 # the floats that FITS GB leave, if 4e-5 needs 14.2 GB (worklog 164, 4.3) and a float held costs SLOPE bytes of the peak (relation.py)
        if 4e-5 not in counted:
            R, _ = made(price=4e-5); counted[4e-5] = R.split.held(); del R; torch.cuda.empty_cache()
        settings["budget"] = int(counted[4e-5] - (14.2 - float(how["fits"])) * 2 ** 30 / float(how["slope"]))
    if "holds" in how: settings["holds"] = float(how["holds"])
    if "price" in how: settings["price"] = float(how["price"])
    R, seconds = made(**settings); split, said = R.split, R.budgeted
    if "price" in settings: counted[settings["price"]] = split.held()
    held = torch.ones(n, dtype=torch.long, device="cuda"); count = torch.zeros(n, dtype=torch.long, device="cuda")
    for p in split.parts: held[p.patches] = torch.maximum(held[p.patches], torch.tensor(p.op.numbers, device="cuda")); count[p.patches] += p.op.numbers
    row = dict(arm=arm, settings=settings, patches=n, held=int(split.held()), flat=len(split.flat_patches), lobed=len(split.lobed_patches), full=len(split.full_patches), parts=sorted((int(p.op.numbers), len(p)) for p in split.parts), seconds=seconds,
               forms={int(v): int((held == v).sum()) for v in held.unique()})
    if said is not None:
        dealt = said["dealt"]
        row["budgeted"] = dict({q: said[q] for q in ("budget", "holds", "price", "at_price", "counted", "held", "left", "refused")}, dealt=len(dealt), dealt_patches=int(sum(d[2] for d in dealt)),
                               dealt_at_first_price=int(sum(1 for d in dealt if abs(d[5] - dealt[0][5]) <= 1e-9 * dealt[0][5])) if dealt else 0, first_dealt=dealt[:10], last_dealt=dealt[-3:])
    if group is not None:
        row["materials"] = [dict(material=int(g), text=scene.groups.info[g].get("text", "")[:60].replace("\n", " "), patches=int((group == g).sum()), holding=int((count[group == g] > 0).sum()), numbers=int(count[group == g].sum()),
                                 forms={int(v): int((held[group == g] == v).sum()) for v in held[group == g].unique()}) for g in sorted(scene.operators) if int(count[group == g].sum()) > 0]
    rows.append(row); json.dump(rows, open(out + ".json", "w"), indent=1); np.save(f"{out}_{arm.replace('=', '_').replace(',', '_').replace('@', 'at')}.npy", held.cpu().numpy().astype(np.int32))
    say(f"{arm}: held {row['held'] / 1e6:.1f} M floats = {4 * row['held'] / 2 ** 20:.0f} MB, lobed {row['lobed']} of {n}, forms {row['forms']}; {seconds:.1f} s" + (f"; budget {said['budget']:,}: price found {said['price']:.4g}, at it {said['at_price']:,}, dealt {len(said['dealt'])} steps, refused {said['refused']}, left {said['left']:,}" if said is not None else ""))
    del R, split, held, count; torch.cuda.empty_cache()
say("OK"); sys.stdout.flush(); os._exit(0)
