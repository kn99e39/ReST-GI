"""references.py SCENE FOLDER NAME;NAME.. [SPP]: path-traced pictures of the scene with an object moved (experiments/coflo140/reference.py: Mitsuba's path tracer on the adapter's camera rays), two halves of SPP
samples a pixel: FOLDER/<scene>_<name>.npz with R0 [2, 3 bands, H, W, 3], EMIT [2, H, W, 3] and the mask of pixels on carrier surfaces. Pictures that are there stay."""

from fast import *                                                      # noqa: F403  (first)

import drjit as dr
import reference                                                        # (experiments/coflo140)


def file_of(folder, scene, name):
    return Path(folder) / f"{scene}_{name}.npz".replace(" ", "_").replace("%", "percent").replace(",", "")


def main():
    name, folder, tests, spp = sys.argv[1], sys.argv[2], [n for n in sys.argv[3].split(";") if n], int(sys.argv[4]) if len(sys.argv) > 4 else 512
    Path(folder).mkdir(parents=True, exist_ok=True)
    scene = Scene(name)
    W, H = scene.adapter.resolution
    for n in tests:
        path = file_of(folder, name, n)
        if path.is_file():
            continue
        scene.place(scene.test(n)[0])
        halves = np.stack([reference.render_bands(mi, dr, scene.adapter, scene.P["depth"], spp, 77001 + 1000 * h, 8).reshape(4, H, W, 3).astype(np.float32) for h in (0, 1)])
        np.savez_compressed(path, R0=halves[:, 1:], EMIT=halves[:, 0], surface=reference.pixel_rois(mi, dr, scene.adapter))
        say("path traced", n)


if __name__ == "__main__":
    main()
    print("OK", flush=True)
    os._exit(0)
