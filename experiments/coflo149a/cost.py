"""cost.py scene arm edits seed out.json: canonical state builds after rigid edits, timed whole, by experiments/coflo149/cost.py (the same edits for a seed). arm: "kept", the
rule of coflo.transport.kept_factors; "new", all factors at every build; "whole", the rule of WL149. Needs the card alone."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import WholePatch                                    # noqa: E402  (coflo before the scene)

from coflo.transport import kept_factors                        # noqa: E402

if sys.argv[2] == "whole":
    kept_factors.KeptFactors, sys.argv[2] = WholePatch, "kept"  # (the backend asks the module for it when it sets a scene up)
runpy.run_path(str(Path(__file__).resolve().parents[1] / "coflo149" / "cost.py"), run_name="__main__")
