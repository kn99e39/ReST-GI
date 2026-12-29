"""same_inputs.py SCENE [SMALL] [--renderer]: whether the lean setup of the trainings (fast.Lean) gives a generator the inputs that the renderer gives it: form factors, patch features, moments of the source state, at
rest and at two placements; and how long they take. Compared are the lean setup that asks for covered parts by kernels and the one that asks as the renderer does, or (--renderer) the renderer itself."""

from placements import *                                                # noqa: F403  (first)

from coflo.transport.generator import GlobalGenerator


def main():
    words = [w for w in sys.argv[1:] if not w.startswith("--")]
    name, small = words[0], float(words[1]) if len(words) > 1 else None
    scene = Scene(name).compile()
    model = GlobalGenerator(octaves=10, by_place=True).to("cuda")
    got = {}
    first, second = "quick", "renderer" if "--renderer" in sys.argv else "slow"
    for kind in (first, second):
        scene.place({})
        t = time.time()
        fast = Fast(scene, model, small=small) if kind == "renderer" else Lean(scene, model, small=small, quick=kind == "quick")
        torch.cuda.synchronize()
        say(kind, "made in", round(time.time() - t, 1), "s")
        rows = []
        for i in range(-1, 4):
            scene.place({} if i < 0 else drawn(name, "many", i), mitsuba=False)
            torch.cuda.synchronize()
            t = time.time()
            geometry, s = fast.inputs()
            torch.cuda.synchronize()
            rows.append(1000 * (time.time() - t))
            if i < 2:
                got[kind, i] = geometry.F.cpu(), geometry.x.cpu(), s.moments.cpu()
        say(kind, "inputs, ms:", [round(r) for r in rows])
        del fast, geometry, s
        torch.cuda.empty_cache()
    for i in (-1, 0, 1):
        off = [float((a.double() - b.double()).norm() / b.double().norm()) for a, b in zip(got[first, i], got[second, i])]
        print("placement", i, first, "against", second, "off by: form factors %.2e, features %.2e, moments %.2e" % tuple(off), "| entries of F", int((got[second, i][0] > 0).sum()), flush=True)


if __name__ == "__main__":
    main()
    print("OK", flush=True)
    os._exit(0)
