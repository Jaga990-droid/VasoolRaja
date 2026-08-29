"""Cross-platform image fixture helpers for OCR evaluation."""
import os
from pathlib import Path

from PIL import ImageFont


def load_test_font(size: int = 42):
    windows_font = Path(os.environ.get("WINDIR", "")) / "Fonts" / "arial.ttf"
    candidates = (
        windows_font,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()
