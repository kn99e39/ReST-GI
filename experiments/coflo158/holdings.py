"""holdings.py: which large tables the renderer holds on the device for the Spaceship without its canopy: every storage of 40 MB and more, with the names by which objects hold it."""
import gc, sys
from ship import *                                                      # noqa: F401,F403
def walk(root, least=40e6):
    seen, found, todo = set(), {}, [("r", root)]
    while todo:
        name, x = todo.pop()
        if id(x) in seen: continue
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            if x.is_cuda: found.setdefault(x.untyped_storage().data_ptr(), (x.untyped_storage().nbytes(), []))[1].append(f"{name} {tuple(x.shape)} {str(x.dtype)[6:]}")
        elif isinstance(x, dict): todo += [(f"{name}[{str(k)[:20]}]", v) for k, v in x.items()]
        elif isinstance(x, (list, tuple, set)): todo += [(f"{name}[{i}]", v) for i, v in enumerate(x)] if len(x) < 5000 else []
        elif type(x).__module__.startswith(("coflo", "types")) or hasattr(x, "__dict__") and type(x).__module__.startswith(("coflo", "ship", "types")): todo += [(f"{name}.{k}", v) for k, v in vars(x).items()] if hasattr(x, "__dict__") else []
        if hasattr(x, "__closure__") and x.__closure__: todo += [(f"{name}<{i}>", c.cell_contents) for i, c in enumerate(x.__closure__) if c is not None]
    rows = sorted(found.values(), key=lambda v: -v[0]); print(f"found {sum(r[0] for r in rows) / 1e9:.2f} GB, allocated {torch.cuda.memory_allocated() / 1e9:.2f}")
    for n, names in rows:
        if n >= least: print(f"  {n / 1e6:7.0f} MB  {min(names, key=len)[:170]}", flush=True)
s = Ship().compile(); s.place(path_of(0), mitsuba=True); r = s.renderer(None); say("renderer"); walk(r); r.update(); r.image(4, 1); say("first update"); walk(r); os._exit(0)
