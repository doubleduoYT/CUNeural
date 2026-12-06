#!/usr/bin/env python3
"""List *names* of types/fields/methods in a Unity Mono game's managed assemblies
that match survival-related keywords, to plan the CUNeural bridge mod.

Reads .NET metadata only (dnfile); no IL, no decompiled code, no assets.
Output is a filtered name index for development. Do not commit the output.

  python scripts/recon_assemblies.py "$CU_GAME_DIR/CasualtiesUnknown_Data/Managed" --out recon.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import dnfile

DEFAULT_KEYWORDS = (r"health|hp\b|hunger|thirst|water|food|blood|bleed|pain|injur|wound|fractur|bone|limb|"
                    r"infect|mood|stamina|energy|temperat|dead|death|die\b|kill|layer|depth|cargo|inventor|"
                    r"item|player|body|spawn|respawn|restart|newgame|new_game|menu|warning|scene|save|"
                    r"timescale|pause|focus|seed")


def _s(x) -> str:
    return str(getattr(x, "value", x) or "")


def scan(path: Path, rx: re.Pattern) -> dict:
    pe = dnfile.dnPE(str(path))
    md = pe.net.mdtables if pe.net else None
    if md is None or md.TypeDef is None:
        return {"assembly": path.name, "error": "no .NET metadata"}
    types = []
    for row in md.TypeDef.rows:
        tname, ns = _s(row.TypeName), _s(row.TypeNamespace)
        fields = [_s(f.row.Name) for f in (row.FieldList or []) if f.row is not None]
        methods = [_s(m.row.Name) for m in (row.MethodList or []) if m.row is not None]
        hit_type = bool(rx.search(tname))
        hit_fields = [f for f in fields if rx.search(f)]
        hit_methods = [m for m in methods if rx.search(m) and not m.startswith(("get_", "set_"))]
        if hit_type or hit_fields or hit_methods:
            types.append({"type": f"{ns}.{tname}" if ns else tname,
                          "n_fields": len(fields), "n_methods": len(methods),
                          "fields": fields if hit_type else hit_fields,
                          "methods": (methods if hit_type else hit_methods)[:60]})
    return {"assembly": path.name, "n_types": len(md.TypeDef.rows), "matches": types}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("managed_dir")
    ap.add_argument("--assemblies", default="Assembly-CSharp*.dll")
    ap.add_argument("--keywords", default=DEFAULT_KEYWORDS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = Path(a.managed_dir)
    all_dlls = sorted(p.name for p in d.glob("*.dll"))
    rx = re.compile(a.keywords, re.I)
    res = {"managed_dlls": all_dlls, "scanned": []}
    for p in sorted(d.glob(a.assemblies)):
        res["scanned"].append(scan(p, rx))
    js = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(js)
    print(js)
    return 0 if res["scanned"] else 1


if __name__ == "__main__":
    sys.exit(main())
