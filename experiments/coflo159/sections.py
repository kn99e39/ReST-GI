"""sections.py: the tables of the sections (AtlasChart._sections) for the yellow parts, whose 9.9 million entries are above the bound of the package (SECTION_ENTRIES, 2^23; 0.4 GB): without them no links between clusters. Kept with the carrier."""
from lego import *                                                      # noqa: F401,F403
s = Lego(); car = s.carrier
for name, k in s.spec.items():
    c = car._charts[k][0]
    if getattr(c, "x_key", None) is None:
        t = time.time(); c.SECTION_ENTRIES = 1 << 24; c._sections(); say(name, "sections", None if c.x_key is None else len(c.x_key), f"{time.time() - t:.1f} s")
for k in ("_mesh_address", "_hit_address"): car.__dict__.pop(k, None)
torch.save(car, KEPT / "carrier.part"); os.replace(KEPT / "carrier.part", KEPT / "carrier.pt"); say("kept"); os._exit(0)
