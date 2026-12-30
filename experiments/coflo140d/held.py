"""held.py SCENE FOLDER GENERATOR.pt ..: the light that each of these weights makes on the held placements, with the inputs of the code on the path, against the traced one (train.errors)."""
import sys
from train import *                                                     # noqa: F403  (first)

if __name__ == "__main__":
    name, folder, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    scene = Scene(name).compile(); scene.place({}); fast = Inputs(scene); held = Records(fast, folder, "held", DEFAULTS["held"], keep=2)
    for f in files:
        mean, _ = errors(GT.load(f)[0], held, scene); print(Path(f).parent.name, {k: round(v, 5) for k, v in mean.items()}, flush=True)
    sys.stdout.flush(); os._exit(0)
