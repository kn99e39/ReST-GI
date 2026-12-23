# Mogwai script: IVD-NIRC (Falcor 4.4) experiment graph from the release's mgpt_flip.py on a chosen scene,
# capturing frames, then exit.
# Usage: run_ivdnirc_local.bat --script=<this file> --logfile=<log>   (interactive desktop session; the .bat sets
#        the working directory to Falcor\Source\Mogwai and the CUDA 11.8 DLL path)
# Env XB_SCENE:  scene path (absolute, or relative to Falcor's data search paths). Default Arcade/Arcade.pyscene
#                (falcor_media package); the paper's scenes are not part of the release.
# Env XB_OUT / XB_NAME / XB_FRAMES / XB_RES: as in restirpt/run_restirpt.py.
import os

exec(open(r"C:\Projects\NIRC_IVD-NIRC\mgpt_flip.py").read())  # defines and adds DefaultRenderGraph

m.loadScene(os.environ.get("XB_SCENE", "Arcade/Arcade.pyscene"))
out_dir = os.environ.get("XB_OUT", os.path.join(os.getcwd(), "xb_out"))
frames = [int(f) for f in os.environ.get("XB_FRAMES", "10,60,120").split(",")]
w, h = (int(x) for x in os.environ.get("XB_RES", "1920x1080").split("x"))
os.makedirs(out_dir, exist_ok=True)
m.resizeSwapChain(w, h)
m.frameCapture.outputDir = out_dir
m.frameCapture.baseFilename = os.environ.get("XB_NAME", "ivdnirc")
m.frameCapture.addFrames(m.activeGraph, frames)
m.clock.exitFrame = max(frames) + 1
