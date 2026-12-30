"""keep.py: the carriers of 141B as merged (both exceptions off) in the form that scenes._kept looks for: under the description of the configuration, which is that of the carriers before (the same meshes, patch sizes and shapes; the rule of the partition is another)."""
import os, torch
B = os.path.expanduser("~/rest_coflo140/dev")
for s in ("lr3", "bmw27"):
    old, new = (torch.load(p, map_location="cpu", weights_only=False) for p in (f"{B}/at154/kept/{s}/{s}_carrier.pt", f"{B}/b141/carriers/{s}_both.pt"))
    a, b = old["carrier"], new["carrier"]; assert [x.shape_id for x in a.specs] == [x.shape_id for x in b.specs] and [float(x.patch_size) for x in a.specs] == [float(x.patch_size) for x in b.specs]
    path = f"{B}/at140d/kept/{s}/{s}_carrier.pt"; os.path.islink(path) and os.unlink(path); print(s, {k: type(v).__name__ for k, v in old.items()}, a.NP, "->", b.NP); torch.save(dict(old, carrier=b, partition=new["what"]), path)
