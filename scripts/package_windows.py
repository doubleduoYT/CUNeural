#!/usr/bin/env python3
"""Build the downloadable CUNeural PC package (zip) WITHOUT any game files.

Contents: source (cuneural/, scripts/, mod/ source, configs/, windows/, docs/),
requirements, README, and optionally model checkpoints. Refuses to include
anything that looks like game data, credentials or private diagnostics, and
writes a MANIFEST.json with sha256 of every file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["cuneural", "scripts", "mod", "configs", "windows", "docs", "requirements.txt", "requirements-onnx.txt",
           "README.md", "pytest.ini", "tests"]
FORBIDDEN = re.compile(
    r"(\.exe|\.dll|\.pdb|_Data[/\\]|\.assets|\.resS|\.resource|globalgamemanagers|UnityPlayer|"
    r"BepInEx[/\\]|private[/\\]|\.enc$|\.pem$|secret|credential|token|\.env$|__pycache__|\.pyc$|runs[/\\])",
    re.IGNORECASE)
ALLOWED_PEM = {"configs/keys/private_diagnostics_pub.pem"}  # public key only


def collect():
    files = []
    for item in INCLUDE:
        p = ROOT / item
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.is_file()]
    return files


def check(rel: str) -> bool:
    if rel in ALLOWED_PEM:
        return True
    return not FORBIDDEN.search(rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist/CUNeural-windows.zip")
    ap.add_argument("--model", action="append", default=[], help="checkpoint .zip to include under models/")
    ap.add_argument("--model-card", default="", help="JSON file describing the models (data source, metrics)")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest, skipped = {}, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in collect():
            rel = f.relative_to(ROOT).as_posix()
            if not check(rel):
                skipped.append(rel)
                continue
            data = f.read_bytes()
            z.writestr(f"CUNeural/{rel}", data)
            manifest[rel] = hashlib.sha256(data).hexdigest()
        for m in args.model:
            mp = Path(m)
            if mp.suffix != ".zip":
                raise SystemExit(f"model must be an SB3 .zip: {m}")
            with zipfile.ZipFile(mp) as mz:   # an SB3 checkpoint holds only policy tensors and metadata
                bad = [n for n in mz.namelist() if FORBIDDEN.search(n)]
                if bad:
                    raise SystemExit(f"refusing model with unexpected entries: {bad[:3]}")
            data = mp.read_bytes()
            z.writestr(f"CUNeural/models/{mp.name}", data)
            manifest[f"models/{mp.name}"] = hashlib.sha256(data).hexdigest()
        if args.model_card:
            card = Path(args.model_card).read_text()
            json.loads(card)
            z.writestr("CUNeural/models/MODEL_CARD.json", card)
        z.writestr("CUNeural/MANIFEST.json", json.dumps({"files": manifest, "game_files_included": False}, indent=2))
        z.writestr("CUNeural/START_HERE.txt",
                   "CUNeural PC package (no game files).\n"
                   "1. powershell -ExecutionPolicy Bypass -File windows\\install.ps1   (add -Cuda for NVIDIA)\n"
                   "2. powershell -ExecutionPolicy Bypass -File windows\\install_bridge.ps1 -Game \"<path>\\CasualtiesUnknown.exe\"\n"
                   "   (copies the game to a research folder; your original game is not modified)\n"
                   "3. powershell -ExecutionPolicy Bypass -File windows\\backup_saves.ps1\n"
                   "4. windows\\run_launcher.bat  - pick the research-copy exe and a model from models\\\n"
                   "Emergency stop: Pause/Break or Ctrl+Shift+X. See docs/survival/README.md.\n")
    print(json.dumps({"out": str(out), "files": len(manifest), "skipped": skipped[:20], "n_skipped": len(skipped)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
