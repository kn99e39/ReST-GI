"""cells.py LABEL=CARRIER.pt .. [-- SHAPE ..]: how unequal the 4 x 4 cells of a patch are in area (the fans of worklog 153 give each a share of a link's light): the area of every cell from 4,096 points spread evenly over the patch.
uneven: the largest cell's area over the mean; empty: the share of cells that hold less than a twentieth of the mean. Over the patches of the shapes named, weighted by area, and patch by patch."""
import sys, torch, coflo                                                 # noqa: F401
args = sys.argv[1:]; shapes = args[args.index("--") + 1:] if "--" in args else []; files = [a.split("=", 1) for a in (args[:args.index("--")] if "--" in args else args)]; N = 1 << 12
for label, path in files:
    c = torch.load(path, map_location="cuda", weights_only=False)["carrier"]; names = [s.shape_id for s in c.specs]; of = c.patch_surface[:c.NP].long().cuda(); area = c.patch_area[:c.NP].double().cuda(); cells = torch.zeros((c.NP, 16), dtype=torch.float64, device="cuda"); gen = torch.Generator(device="cuda").manual_seed(1)
    asked = torch.isin(of, torch.tensor([names.index(s) for s in shapes], device="cuda")) if shapes else torch.ones(c.NP, dtype=torch.bool, device="cuda")
    for p in torch.nonzero(asked)[:, 0].split(64):
        patch = p.repeat_interleave(N); q = torch.rand((len(patch), 4), generator=gen, dtype=torch.float64, device="cuda"); q = c.uniform_q(patch, q) if hasattr(c, "uniform_q") else q
        k = (q[:, :2] * 4).long().clamp(0, 3); cells.view(-1).index_add_(0, patch * 16 + k[:, 0] * 4 + k[:, 1], torch.ones(len(patch), dtype=torch.float64, device="cuda") / N)
    uneven, empty = cells.amax(1) * 16, (cells < 1 / 320).double().mean(1)
    say = lambda on: f"patches {int(on.sum())}, largest cell over the mean {float((uneven * area)[on].sum() / area[on].sum()):.2f}, cells with nearly nothing {100 * float((empty * area)[on].sum() / area[on].sum()):.0f} %"
    print(f"{label:12s} these together: {say(asked)}", flush=True)
    for s in shapes:
        on = of == names.index(s); print(f"{label:12s} {s}: {say(on)}"); o = torch.nonzero(on)[:, 0]; o = o[area[o].argsort(descending=True)][:9]; print("     area, largest over mean, empty cells:", [(round(float(area[i]), 3), round(float(uneven[i]), 1), int((cells[i] < 1 / 320).sum())) for i in o])
sys.stdout.flush()
