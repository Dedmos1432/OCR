
from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def render_input(path: str | Path, dpi: int = 300) -> list[np.ndarray]:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return _render_pdf(path, dpi)
    if path.suffix.lower() in IMAGE_EXT:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Не удалось прочитать изображение: {path}")
        return [img]
    raise ValueError(f"Неподдерживаемый тип файла: {path.suffix}")


def _render_pdf(path: Path, dpi: int) -> list[np.ndarray]:
    from pdf2image import convert_from_path
    pages = convert_from_path(str(path), dpi=dpi)
    out = []
    for p in pages:
        arr = np.array(p.convert("RGB"))
        out.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return out
