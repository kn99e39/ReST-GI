"""with_carrier.py CARRIER.pt SCRIPT args ..: runs a script of another experiment with this carrier in the place of the one that it keeps or builds."""
import runpy, sys
from pathlib import Path
import coflo                                                            # noqa: F401  (first)
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch
path, script = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[2:]; sys.path.insert(0, str(Path(script).resolve().parent))
from coflo.geometry import surfaces
import scenes
CARRIER = torch.load(path, map_location="cuda", weights_only=False)["carrier"]
if not hasattr(CARRIER, "world"): CARRIER.world = [tuple(x.cpu() for x in p) for p in CARRIER._matrices]
CARRIER.world[:] = [tuple(x.cpu() for x in p) for p in CARRIER.world]
if isinstance(CARRIER._matrices, list): CARRIER._matrices = surfaces._OnDevice(CARRIER.world, CARRIER.device)
scenes.kept_carrier = lambda P, adapter, build: CARRIER
surfaces.SurfaceCarrier = lambda *a, **k: CARRIER                       # (loaded already: nothing asks for the class by its name after this)
print("carrier", path, CARRIER.NP, "patches", flush=True); runpy.run_path(script, run_name="__main__")
