"""targets.py SCENE FOLDER SET COUNT LAUNCHES [LANE LANES]: traces the light of the placements 0 .. COUNT - 1 of a set (placements.py) into FOLDER/SET/<index>.pt; files that are there stay. SET: many, rest,
held (two halves of LAUNCHES each), or tests: the tests of moves.json that have no traced light yet, into COFLO140B_TRACED/<scene>_more.npz (two halves, flux per patch)."""

from placements import *                                                # noqa: F403  (first)


def main():
    name, folder, what, count, launches = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    lane, lanes = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 1)
    scene = Scene(name)
    if what == "tests":
        return tests(scene, launches)
    path_of(folder, what, 0).parent.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(lane, count, lanes) if not path_of(folder, what, i).is_file()]
    if os.environ.get("COFLO140B_FROM_THE_END"):                        # (a helper: works towards the lane that began at the front)
        todo.reverse()
    say(f"{len(todo)} placements of {what} for lane {lane} of {lanes}")
    begin, beat = time.time(), os.environ.get("COFLO140B_BEAT")
    for n, i in enumerate(todo):
        if path_of(folder, what, i).is_file():                          # (a helper was here)
            continue
        scene.place(drawn(name, what, i))
        seed = SEEDS[what][1] + APART * i
        got = [trace(scene, seed + 32 * h, launches) for h in ((0, 1) if what == "held" else (0,))]
        bins, places = (torch.stack(x) if what == "held" else x[0] for x in zip(*got))
        path = path_of(folder, what, i)
        torch.save(dict(bins=bins.cpu(), places=places.cpu(), moves=drawn(name, what, i), launches=launches, seed=seed), path.with_suffix(f".{os.getpid()}.tmp"))
        path.with_suffix(f".{os.getpid()}.tmp").replace(path)
        if beat:
            Path(beat).touch()                                          # (Dr.Jit 0.4.6 can hang for good when the card is full: worklog 140, 5.5; the chain looks at this file)
        if n in (0, 4) or n % 50 == 49:
            say(f"{n + 1} of {len(todo)}, {(time.time() - begin) / (n + 1):.2f} s each")


def tests(scene, launches):
    data = Path(os.environ["COFLO140B_TRACED"])
    there, path = np.load(data / f"{scene.name}.npz").files, data / f"{scene.name}_more.npz"
    out = dict(np.load(path)) if path.is_file() else {}
    for k, t in enumerate(MOVES[scene.name]["tests"]):
        key = f"{t['name']}|traced"
        if key in there or key in out:
            continue
        scene.place(scene.test(t["name"])[0])
        out[key] = np.stack([trace(scene, 9_000_000 + 1000 * k + 32 * h, launches)[0].sum(1).cpu().numpy() for h in (0, 1)])
        say("traced", t["name"])
        np.savez_compressed(path, **out)


if __name__ == "__main__":
    main()
    print("OK", flush=True)
    os._exit(0)
