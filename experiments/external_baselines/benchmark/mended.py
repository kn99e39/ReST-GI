"""mended.py: the living room with its shelf one millimetre off the wall (protocol, amendment 5): the folder C:/Projects/Baseline_Benchmark/lr3m with the motions, the camera and the settings of lr3, unchanged, and the exported scene made anew from lr3m/scene/scene_lr3_shelf.xml. CPU only."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
B = Path("C:/Projects/Baseline_Benchmark"); A, L = B / "lr3", B / "lr3m"; XML = L / "scene/scene_lr3_shelf.xml"; own, c1 = L / "media/own/LivingRoom3", L / "media/c1/LivingRoom3"
subprocess.run([sys.executable, str(B / "src_lr3/Scenes/export_lr3.py"), str(own), "-1.419781,0.289521,-1.905593"], check=True, env=dict(os.environ, LR3_XML=str(XML)), cwd=B / "src_lr3")
shutil.copytree(own, c1, dirs_exist_ok=True); camera = {l.split()[0]: l for l in (A / "media/c1/LivingRoom3/scene.txt").read_text().splitlines() if l.split()[0] in ("eye", "right", "up", "forward")}
(c1 / "scene.txt").write_text("\n".join(camera.get(l.split()[0], l) for l in (own / "scene.txt").read_text().splitlines()) + "\n", newline="\n")
shutil.copytree(A / "poses", L / "poses", dirs_exist_ok=True); shutil.copytree(A / "bin/nrc", L / "bin/nrc", dirs_exist_ok=True)
for f in ("settings.json", "settings_restir.json"): shutil.copy(A / f, L / f)
C = json.loads((A / "conditions.json").read_text()); S = C["scenes"]["lr3"]; S["xml"] = XML.as_posix(); S["files"] = {f"{q}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for q in ("own", "c1") for p in sorted((L / "media" / q / "LivingRoom3").iterdir())}; (L / "conditions.json").write_text(json.dumps(C, indent=1), newline="\n")
a, b = ((q / "media/own/LivingRoom3/scene.txt").read_text().splitlines() for q in (A, L)); print("lines of scene.txt that differ:", [(x, y) for x, y in zip(a, b) if x != y])
