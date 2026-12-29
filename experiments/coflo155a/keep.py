"""keep.py: WL155A: makes a trained network the one that the renderer takes for the Dining Room by default.

    python keep.py net.pt [folder]      (folder: that of the package, coflo/rendering/networks, if it is not named)

The file is written in half precision, as the network runs, under the mark of the scene; a former one of the scene goes."""

import sys
import time
from pathlib import Path

import dining                                                           # first (experiments/coflo150)
import torch

from coflo.rendering.reconstructor import NETWORKS, Network, Reconstructor, mark


def main(source, folder=NETWORKS):
    car = dining.Room(64, 64, log=lambda s: None).carrier
    t = time.perf_counter()
    name, folder = mark(car), Path(folder)
    print(f"mark {name}, {1e3 * (time.perf_counter() - t):.1f} ms for {sum(len(s.mesh.faces) for s in car.specs if s.kind == 'mesh'):,} triangles")
    kept = torch.load(source, map_location="cpu", weights_only=True)
    net = Network(kept["kind"])
    net.load_state_dict(kept["state"])
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"*_{name}.pt"):
        old.unlink()
    file = folder / f"dining_room_{name}.pt"
    Reconstructor.save(net, file, steps=kept["steps"])
    print(file, file.stat().st_size, "bytes")
    dining.end()


if __name__ == "__main__":
    main(*sys.argv[1:])
