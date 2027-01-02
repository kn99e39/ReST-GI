"""in_force.py SCRIPT args..: a script that makes its Spaceship by experiments/coflo158/ship.py, Ship(True) (the carrier from before worklog 141B, 4,551 patches, and a Reconstructor trained on it), run as it is on what is in force:
experiments/coflo162/three.py, Three("original") (4,516 patches), with its own Reconstructor."""
import os, runpy, sys
REPO = "C:/Projects/ReST-GI"; os.environ.update(COFLO158_PATHS="2", COFLO158_BUDGET="256")
sys.path[:0] = [REPO, REPO + "/experiments/coflo162", REPO + "/experiments/coflo158", REPO + "/experiments/camera_sample_cost"]
import three
NET = REPO + "/results/coflo162/three/reconstructor_original.pt"


class Now(three.Three):
    def __init__(self, glass=True, size=(640, 360)):
        super().__init__("original", size); assert self.carrier.NP == 4516, self.carrier.NP; print("partition in force:", self.carrier.NP, "patches", flush=True)

    def renderer(self, model=None, **k):
        if k.get("reconstructor"): k["reconstructor"] = NET
        return super().renderer(model, **k)


three.S.Ship = Now
sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0]))); runpy.run_path(sys.argv[0], run_name="__main__")
