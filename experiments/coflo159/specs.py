"""specs.py: what charts.py cuts: every mesh of the Lego scene with its rest frame, by the partition in force (COFLO159_KEPT/charts/spec_*.pkl)"""
import os, pickle, sys
import coflo                                                            # noqa: F401  (first)
import mitsuba as mi
import numpy as np
mi.set_variant("cuda_ad_rgb")
from pathlib import Path
HERE = Path(__file__).resolve().parent; os.environ.setdefault("COFLO144_LEGO", "C:/Projects/ReST-GI/results/coflo144/lego"); sys.path[:0] = [str(HERE.parent / "coflo144")]
import lego_scene                                                       # noqa: E402
from coflo.geometry import surfaces                                     # noqa: E402
from coflo.geometry.atlas import AtlasOptions                           # noqa: E402
from coflo.physical.optical_scene import OpticalSceneAdapter            # noqa: E402
OUT = Path(os.environ.get("COFLO159_KEPT", "C:/Projects/ReST-GI/results/lego/kept_141b")) / "charts"; OUT.mkdir(parents=True, exist_ok=True)
scene, media, glass = lego_scene.build(mi, .05, 64); a = OpticalSceneAdapter(scene, .2, media=media, dielectrics=glass, mesh=dict(partition="atlas", atlas=AtlasOptions(min_fraction=.02)))


class Asked:
    """In place of an AtlasChart: what it would have been made from."""
    kept = []

    def __init__(self, mesh, rest, *a, **k):
        spec = next(s for s in SPECS if s.mesh is mesh); pickle.dump((spec, np.asarray(rest.cpu() if hasattr(rest, "cpu") else rest)), open(OUT / f"spec_{len(self.kept)}.pkl", "wb")); self.kept.append(spec.shape_id); print(len(self.kept) - 1, spec.shape_id, len(mesh.faces), "triangles, patch", spec.patch_size, spec.atlas, flush=True)
        if len(self.kept) == len(SPECS): os._exit(0)
        self.G = self.NP = 1; self.two_sided = False


SPECS, surfaces.AtlasChart = a.specs, Asked
surfaces.SurfaceCarrier(a.specs, device="cpu")
