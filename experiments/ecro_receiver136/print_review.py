"""Print the reviewer HTML and validate file provenance and PDF layout."""

import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic, sleep, time_ns

from PIL import Image, ImageOps
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evaluation/136"
RAW = ROOT / "results/receiver136/primary"
QA = ROOT / "results/receiver136/qa"
HERE = ROOT / "experiments/ecro_receiver136"
HEADINGS = [
    "Functional receiver fidelity and information loss", "The archived smooth-sphere failure",
    "Historical and integrated contracts", "Receiver dataflow and angular loss",
    "Input, capacity and receiver action", "Spatial generality and ordinary transport",
    "Causal findings and remaining decisions", "Protocol, provenance and reproduction",
]
SCENES = ["SPH", "SPH_moved", "SPH_rgb", "SPH_short", "SPH_edge"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class LinkCheck(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href"):
                assert (OUT / value).is_file(), value


def main():
    QA.mkdir(parents=True, exist_ok=True)
    LinkCheck().feed((OUT / "index.html").read_text(encoding="utf-8"))
    tag = time_ns()
    temp = QA / f"print-{tag}.pdf"
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    subprocess.Popen([str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                      f"--user-data-dir={QA / f'edge-{tag}'}", f"--print-to-pdf={temp}", (OUT / "index.html").as_uri()],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = monotonic() + 45
    while monotonic() < deadline:
        if temp.is_file():
            data = temp.read_bytes()
            if data.startswith(b"%PDF-") and b"%%EOF" in data[-64:]:
                break
        sleep(.3)
    else:
        raise RuntimeError("The HTML print did not finish")
    pdf = pdfium.PdfDocument(temp)
    assert len(pdf) == len(HEADINGS), (len(pdf), len(HEADINGS))
    for i, heading in enumerate(HEADINGS):
        page = pdf[i]
        width, height = page.get_size()
        assert abs(width - 841.92) < .15 and abs(height - 594.96) < .15
        text = page.get_textpage()
        content = " ".join(text.get_text_bounded().split())
        assert heading in content and f"{i + 1} / {len(HEADINGS)}" in content, (i, content[:300])
        png = page.render(scale=1.45).to_pil()
        png.save(QA / f"page-{i + 1}.png")
        text.close()
        page.close()
        print(i + 1, heading, flush=True)
    pdf.close()
    shutil.copyfile(temp, OUT / "index.pdf")
    for start in (1, 5):
        canvas = Image.new("RGB", (1220, 880), "#dae7e6")
        for i in range(4):
            with Image.open(QA / f"page-{start + i}.png") as png:
                tile = ImageOps.contain(png.convert("RGB"), (590, 418))
            canvas.paste(tile, (10 + i % 2 * 610, 10 + i // 2 * 440))
        canvas.save(QA / f"montage-{start}.png")
    raw_hashes = {}
    protocol_id = sha(HERE / "protocol.json")
    for name in SCENES:
        d = json.loads((OUT / f"{name}.json").read_text())
        assert d["capture"]["protocol_sha256"] == protocol_id
        assert d["surface"]["split_difference_rel_l2"] < .2
        assert d["oracle"]["native_eval_rel_l2"] < 1e-5
        for k, v in d["artifacts"].items():
            assert sha(RAW / k) == v
        raw_hashes.update(d["artifacts"])
    files = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
             for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"}
    record = dict(batch="WL136", renderer="Microsoft Edge headless", paper="A4 landscape",
                  source="index.html", pages=len(HEADINGS), files=files,
                  raw_root=str(RAW.relative_to(ROOT)), raw_hashes=raw_hashes,
                  experiment_sources={p.name: sha(p) for p in sorted(HERE.iterdir()) if p.is_file()})
    (OUT / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(len(files), "package files and", len(raw_hashes), "raw hashes verified")


if __name__ == "__main__":
    main()
