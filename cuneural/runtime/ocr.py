"""Text-only screen reading with tesseract (menus, prompts, error dialogs).

Returns words and boxes, never pixels, so results can be logged publicly.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from typing import Optional

import numpy as np


def available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_words(img: Optional[np.ndarray], min_conf: float = 60.0, psm: int = 11) -> list[dict]:
    """Words with confidence and image-relative boxes [x, y, w, h]."""
    if img is None or not available():
        return []
    from PIL import Image
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        Image.fromarray(np.asarray(img)).convert("L").save(f.name)
        try:
            r = subprocess.run(["tesseract", f.name, "-", "--psm", str(psm), "tsv"], capture_output=True,
                               text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return []
    words = []
    for ln in r.stdout.splitlines()[1:]:
        c = ln.split("\t")
        if len(c) == 12 and c[11].strip():
            try:
                conf = float(c[10])
            except ValueError:
                continue
            if conf >= min_conf:
                words.append({"text": c[11].strip(), "conf": round(conf),
                              "box": [int(c[6]), int(c[7]), int(c[8]), int(c[9])]})
    return words


def find_text(img: np.ndarray, pattern: str, words: Optional[list[dict]] = None) -> Optional[dict]:
    """First word matching ``pattern`` (case-insensitive regex), or None."""
    rx = re.compile(pattern, re.I)
    for w in words if words is not None else ocr_words(img):
        if rx.search(w["text"]):
            return w
    return None
