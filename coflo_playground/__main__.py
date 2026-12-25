"""python -m coflo_playground [--scene near|sss|area|glass|cushion|mock] [options]"""

import argparse
import json
import sys
import webbrowser

from . import tailnet
from .engine import PATCH_VIEWS, PRESETS, Engine, Settings
from .server import serve


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m coflo_playground", description=__doc__)
    ap.add_argument("--scene", default="near", choices=["near", "sss", "area", "glass", "cushion", "mock"],
                    help="near / sss: WL101 rooms, area: WL138 area-light room (trained Phase C components); "
                         "glass: WL130A A_SPH glass sphere room (coflo_playground/train_glass.py components); "
                         "cushion: WL141A room with the LR3 cushion and a cube (no trained components); "
                         "mock: CPU stand-in for trying the viewport without a GPU")
    ap.add_argument("--checkpoints", default=None,
                    help="directory with <scene>_operators.pt, <scene>_generator.pt; "
                         "default results/coflo139/phase_c, for glass results/coflo_playground/glass (the sss medium "
                         "kernel is results/coflo139a/atom_v2/atom_kernel.pt, scenes.MEDIUM_KERNEL)")
    ap.add_argument("--partition", default="atlas", choices=["grid", "atlas"],
                    help="cushion only: how its meshes are cut into patches (atlas: WL141A UV atlas, the default; grid: WL141 candidate)")
    ap.add_argument("--patch-view", default="off", choices=PATCH_VIEWS,
                    help="patch view at the start: patch borders over the image, or one colour per patch")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--preset", default="draft", choices=sorted(PRESETS),
                    help="state budget (launches x packets): " + ", ".join(
                        f"{k} = {v['launches']} x 2^{v['packets'].bit_length() - 1}" for k, v in PRESETS.items()))
    ap.add_argument("--edit-mode", default="inplace", choices=["inplace", "rebuild"],
                    help="inplace: edit the Mitsuba scene and move the carrier; rebuild: new adapter per edit (Phase D)")
    ap.add_argument("--state-memory", default="auto", choices=["auto", "device", "host"],
                    help="where the emitted states are summed during a build")
    ap.add_argument("--readout", default=None, choices=["first", "second"],
                    help="where the camera reads the state: first hit (the default readout of CoFLO) or second hit "
                         "(the earlier readout, kept for comparison)")
    ap.add_argument("--coupling", default=None, choices=["links", "traced"],
                    help="the coupling C of a state build: from the link relation of the carrier (no sampling noise; "
                         "the default with the first-hit readout) or traced")
    ap.add_argument("--factors", default="kept", choices=["kept", "new"],
                    help="the Global generator's factors in a state build after an edit: kept where their inputs have hardly "
                         "changed (first-hit readout with the link coupling), or all made again")
    ap.add_argument("--no-generator", action="store_true", help="Single-flight state only (no Global generator)")
    ap.add_argument("--no-auto-update", action="store_true", help="build the state only on request")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8139)
    ap.add_argument("--tailnet", action=argparse.BooleanOptionalAction, default=False,
                    help="also reachable from the user's other Tailscale machines, for as long as the playground runs")
    ap.add_argument("--open", action="store_true", help="open the viewport in the default browser")
    ap.add_argument("--selfcheck", action="store_true",
                    help="compare in-place editing with a full rebuild at one moved configuration, print, and exit")
    a = ap.parse_args(argv)
    if a.tailnet and a.host != "127.0.0.1":
        ap.error("--tailnet passes requests on to 127.0.0.1; leave --host out or add --no-tailnet")
    names = tailnet.host_names() if a.tailnet and not a.selfcheck else []       # before the scene is loaded: fails early

    if a.selfcheck:
        if a.scene == "mock":
            ap.error("--selfcheck needs a CoFLO scene")
        from .backend_coflo import selfcheck
        result = selfcheck(a.scene, min(a.resolution, 128), partition=a.partition)
        print(json.dumps(result, indent=1), flush=True)
        return 0 if result["ok"] else 1

    settings = Settings(resolution=a.resolution, auto_update=not a.no_auto_update, patch_view=a.patch_view,
                        **PRESETS[a.preset])
    if a.scene == "mock":
        from .backend_mock import MockBackend
        backend = MockBackend(a.resolution)
    else:
        from .backend_coflo import CofloBackend
        print(f"[playground] loading scene {a.scene} and its learned components ...", flush=True)
        backend = CofloBackend(a.scene, a.resolution, checkpoints=a.checkpoints, edit_mode=a.edit_mode,
                               state_memory=a.state_memory, generator=not a.no_generator, partition=a.partition,
                               readout=a.readout, coupling=a.coupling, factors=a.factors)
    engine = Engine(backend, settings)
    httpd = serve(engine, a.host, a.port, names)
    url = f"http://{a.host}:{a.port}/"
    print(f"[playground] viewport: {url}   (Ctrl+C to stop)", flush=True)
    try:
        if a.tailnet:
            print(f"[playground] tailnet:  {tailnet.publish(a.port)}", flush=True)
        if a.open:
            webbrowser.open(url)
        engine.run()
    except KeyboardInterrupt:
        pass
    finally:
        if a.tailnet:
            try:
                tailnet.unpublish(a.port)
            except RuntimeError as e:
                print(f"[playground] {e}", flush=True)
        httpd.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
