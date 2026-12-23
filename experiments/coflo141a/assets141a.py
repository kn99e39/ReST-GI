"""WL141A: access to the cached scene meshes (mesh_cache.py)."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results" / "coflo141a" / "cache"


class Scene:
    def __init__(self, name, cache=None):
        self.name = name
        self.data = np.load(Path(cache or CACHE) / f"{name}.npz", allow_pickle=False)
        self.ids = [str(s) for s in self.data["ids"]]

    def mesh(self, sid):
        d = self.data
        get = lambda k: d[f"{k}|{sid}"] if f"{k}|{sid}" in d.files else None
        return dict(id=sid, V=get("V"), F=get("F"), N=get("N"), UV=get("UV"), two=bool(get("two")), emit=bool(get("emit")))

    def meshes(self, emitters=False):
        for sid in self.ids:
            m = self.mesh(sid)
            if emitters or not m["emit"]:
                yield m
