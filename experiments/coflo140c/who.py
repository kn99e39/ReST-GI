"""who.py SCENE: what holds the memory of the renderer after a build without a generator."""
from scene import *                                                     # noqa: F403  (first)
scene = Scene(sys.argv[1]).compile(); scene.place({}); gc.collect(); torch.cuda.empty_cache()


def who(what):
    rows, met = [], set()
    for o in gc.get_objects():
        if type(o) in (torch.Tensor, torch.nn.Parameter) and o.is_cuda and o.untyped_storage().data_ptr() not in met:
            met.add(o.untyped_storage().data_ptr()); rows.append((o.untyped_storage().nbytes() / 1e9, o))
    rows.sort(key=lambda r: -r[0]); say(what, "sum %.1f GB" % sum(r[0] for r in rows))
    for size, o in rows[:14]:
        names = [k for x in gc.get_referrers(o) if isinstance(x, dict) for k, v in list(x.items()) if v is o][:2]
        print("    %.2f GB" % size, tuple(o.shape), str(o.dtype)[6:], names, flush=True)


who("scene")
r = FirstHitRenderer(scene.adapter, scene.carrier, scene.operators, scene.spatial, None, (scene.features, scene.frame), clusters=True, reconstructor=None); who("renderer")
try:
    r.update(); who("a build without a generator")
except torch.OutOfMemoryError as e:
    say("out of memory", str(e)[:200]); who("then")
sys.stdout.flush(); os._exit(0)
