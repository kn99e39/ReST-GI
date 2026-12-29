"""turned_default.py: WL155A: the measurement of experiments/coflo155/turned.py (the light and the objects turned; every image against the same state without noise) in the renderer's default settings.

    python turned_default.py out.json out.npz name=net.pt .."""

import sys

import turned                                                           # (experiments/coflo155)
from views import as_by_default

from coflo.rendering.reconstructor import Reconstructor

if __name__ == "__main__":
    as_by_default()
    turned.main(*sys.argv[1:3], {a.split("=")[0]: Reconstructor(a.split("=", 1)[1]) for a in sys.argv[3:]})
