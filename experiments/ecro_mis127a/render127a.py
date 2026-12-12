"""render127 unchanged except the native oracle tables use the scene's qualified evaluation tier (protocol127a.json render):
TABLE_SPP per half = the largest final tier of the validation panels (BMW27 4,096; LR3 512 unless a panel was extended).

    python render127a.py ROOT SCENE
"""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ecro_mis127"))
import render127 as R  # noqa: E402
import ladder127a as L  # noqa: E402


def main(root, kind):
    ladder = json.loads((root/kind/"ladder.json").read_text())
    R.TABLE_SPP = max(ladder["final_tier"][str(p)] for p in L.VALIDATION)
    print("RENDER_ORACLE_TABLE_SPP", kind, R.TABLE_SPP, flush=True)
    return R.run(root, kind)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
