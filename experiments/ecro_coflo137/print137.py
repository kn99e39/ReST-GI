"""Print and validate the reviewer HTML in the PDF environment."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic, sleep, time_ns

from PIL import Image, ImageOps
import pypdfium2 as pdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evaluation/137"
QA = ROOT / "results/coflo137/qa"
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
TITLES = ("WL137 · CoFLO scene integration", "Functional capacity before learning",
          "Composition, direction and prior fidelity", "Matched historical renders", "Frozen edits, memory and scope")


def main():
    QA.mkdir(parents=True, exist_ok=True)
    token = time_ns()
    temp = QA / f"print-{token}.pdf"
    subprocess.Popen([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                      f"--user-data-dir={QA / str(token)}", f"--print-to-pdf={temp}", (OUT / "index.html").as_uri()],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    until = monotonic() + 45
    while monotonic() < until:
        if temp.is_file() and temp.read_bytes().rstrip().endswith(b"%%EOF"):
            break
        sleep(.3)
    else:
        raise RuntimeError("Edge did not finish printing")
    doc = pdf.PdfDocument(temp)
    assert len(doc) == len(TITLES), len(doc)
    mosaic = Image.new("RGB", (1200, 428 * ((len(TITLES) + 1) // 2)), "#e1edec")
    for i, title in enumerate(TITLES):
        page = doc[i]
        width, height = page.get_size()
        assert abs(width - 841.92) < .15 and abs(height - 594.96) < .15
        text = page.get_textpage().get_text_bounded()
        assert title in text and f"{i+1} / {len(TITLES)}" in text, text[:400]
        img = page.render(scale=1.45).to_pil().convert("RGB")
        img.save(QA / f"page-{i+1}.png")
        mosaic.paste(ImageOps.contain(img, (583, 415)), (7 + i % 2 * 600, 7 + i // 2 * 428))
        print(title)
    doc.close()
    shutil.copyfile(temp, OUT / "index.pdf")
    mosaic.save(QA / "montage.png")
    files = {p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps(dict(pages=len(TITLES), source="index.html", files=files), indent=2))


if __name__ == "__main__":
    main()
