"""Verify the printed HTML report and render every page for inspection."""

import argparse
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

from review118e import FIGURE_NOTES, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with fitz.open(args.pdf) as pdf:
        assert len(pdf) == 1 + len(FIGURE_NOTES), f"Unexpected PDF page count {len(pdf)}"
        assert "Independent physical boundary estimates" in pdf[0].get_text()
        sheet = Image.new("RGB", (1000, 2 * 365), "#e1e6e9")
        draw = ImageDraw.Draw(sheet)
        for i, page in enumerate(pdf):
            if i:
                title, caption = list(FIGURE_NOTES.values())[i - 1]
                words = " ".join(page.get_text().split())
                assert title in words, (i, title, words)
                assert caption in words, (i, caption, words)
                assert len(page.get_image_info()) == 1, (i, len(page.get_image_info()))
                image = fitz.Rect(page.get_image_info()[0]["bbox"])
                assert page.rect.contains(image) and image.height > 300, (i, image)
            file = args.scratch / f"page_{i + 1:02d}.png"
            page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(file)
            thumb = Image.open(file)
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
        args.manifest.write_text(json.dumps(contents, indent=2))
    print(f"Verified {len(FIGURE_NOTES) + 1} pages, all figure captions, and PDF placement")


if __name__ == "__main__":
    main()
