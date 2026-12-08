"""Verify the printed HTML report and render every page for inspection."""

import argparse
import json
import subprocess
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw
from pypdf import PdfReader

from review118e import FIGURE_NOTES, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--pdftoppm", default="pdftoppm")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    notes = [note for name, note in FIGURE_NOTES.items() if args.candidate or "_candidate_" not in name]
    pages = PdfReader(args.pdf).pages
    assert len(pages) == 1 + len(notes), f"Unexpected PDF page count {len(pages)}"
    introduction = pages[0].extract_text()
    assert "Independent physical boundary estimates" in introduction
    if args.candidate:
        assert "Static spatial-projection candidate" in introduction
    for i, (page, (title, caption)) in enumerate(zip(pages[1:], notes), 2):
        words = " ".join(page.extract_text().split())
        assert title in words, (i, title, words)
        assert caption in words, (i, caption, words)
        assert len(page.images) == 1, (i, len(page.images))
    sheet = Image.new("RGB", (1000, ((len(pages) + 3) // 4) * 365), "#e1e6e9")
    draw = ImageDraw.Draw(sheet)
    prefix = args.scratch / f"render_{uuid4().hex}"
    subprocess.run([args.pdftoppm, "-r", "108", "-png", str(args.pdf), str(prefix)], check=True)
    renders = sorted(prefix.parent.glob(f"{prefix.name}-*.png"), key=lambda f: int(f.stem.split("-")[-1]))
    assert len(renders) == len(pages), (len(renders), len(pages))
    for i, render in enumerate(renders):
        page_image = args.scratch / f"page_{i + 1:02d}.png"
        render.replace(page_image)
        with Image.open(page_image) as thumb:
            thumb.thumbnail((234, 328))
            x, y = (i % 4) * 250, (i // 4) * 365
            sheet.paste(thumb, (x + 8, y + 8))
            draw.text((x + 10, y + 340), f"Page {i + 1}", fill="#10232a")
    sheet.save(args.scratch / "contact_sheet.png")
    if args.manifest:
        contents = json.loads(args.manifest.read_text())
        contents["files"][args.pdf.name] = sha(args.pdf)
        for name, expected in contents["files"].items():
            assert sha(args.manifest.parent / name) == expected, name
        args.manifest.write_text(json.dumps(contents, indent=2), newline="\n")
    print(f"Verified {len(notes) + 1} pages and all figure captions. Page renders are ready for visual review.")


if __name__ == "__main__":
    main()
