#!/usr/bin/env python3
"""What a YouTube-like ingest sees at the start of our RTMP stream (a received FLV, stream copy).

Checks that only a strict ingest cares about and validate_file does not:
  - the first video packet is a key frame, and a key frame arrives within 2.5 s
  - audio and video timestamps start close together (|start gap| < 1 s)
  - interleaving: in file order, how far the audio and video timestamps run apart
    (max |audio_pts - video_pts| at the same position); an ingest buffers by the lagging stream,
    so a gap of several seconds can keep the preview "preparing" while data still arrives
  - timestamps never go backwards per stream, and no gap > 1 s inside a stream
Prints one JSON line. Derived numbers only.
"""

from __future__ import annotations

import json
import subprocess
import sys


def main(path: str, limit_s: float = 30.0):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "packet=stream_index,codec_type,pts_time,dts_time,flags",
                          "-of", "json", path], capture_output=True, text=True, timeout=120)
    pk = json.loads(out.stdout or "{}").get("packets", [])
    pk = [p for p in pk if p.get("pts_time") not in (None, "N/A")]
    v = [p for p in pk if p.get("codec_type") == "video"]
    a = [p for p in pk if p.get("codec_type") == "audio"]
    rep = {"packets": len(pk), "video": len(v), "audio": len(a)}
    if not v or not a:
        rep["ok"] = False
        print(json.dumps(rep)); return
    t = lambda p: float(p["pts_time"])  # noqa: E731
    rep["video_start"], rep["audio_start"] = round(t(v[0]), 3), round(t(a[0]), 3)
    rep["start_gap_s"] = round(t(a[0]) - t(v[0]), 3)
    rep["first_video_key"] = "K" in (v[0].get("flags") or "")
    key = [t(p) for p in v if "K" in (p.get("flags") or "")]
    rep["first_key_s"] = round(key[0] - t(v[0]), 3) if key else None
    last = {"video": None, "audio": None}
    worst, back, gaps = 0.0, 0, {"video": 0.0, "audio": 0.0}
    for p in pk:
        ct = p["codec_type"]
        if ct not in last:
            continue
        x = float(p["dts_time"]) if p.get("dts_time") not in (None, "N/A") else t(p)  # decode order
        if last[ct] is not None:
            if x < last[ct] - 1e-6:
                back += 1
            gaps[ct] = max(gaps[ct], x - last[ct])
        last[ct] = x
        if last["video"] is not None and last["audio"] is not None and x - t(v[0]) < limit_s:
            worst = max(worst, abs(last["audio"] - last["video"]))
    rep["max_interleave_gap_s"] = round(worst, 3)
    rep["backwards"] = back
    rep["max_gap_s"] = {k: round(g, 3) for k, g in gaps.items()}
    rep["ok"] = (rep["first_video_key"] and rep["first_key_s"] is not None and rep["first_key_s"] <= 2.5
                 and abs(rep["start_gap_s"]) < 1.0 and worst < 1.0 and back == 0
                 and max(gaps.values()) < 1.0)
    print(json.dumps(rep))


if __name__ == "__main__":
    main(sys.argv[1])
