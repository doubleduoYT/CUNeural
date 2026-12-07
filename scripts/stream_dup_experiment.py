#!/usr/bin/env python3
"""Which way of adding game sound keeps the screen capture at full rate? (Windows runner)

Attempt 5's preflight showed 78 % duplicated video frames as soon as the dshow audio input was
added (without it: about 1-3 %). Each variant encodes 15 s of desktop + sound with the live
encoding settings to a local file and reports the duplicated-frame share from ffmpeg's progress:

  silent        anullsrc (baseline, no capture device)
  dshow         current live input (dshow, audio_buffer_size 50)
  dshow_wall    dshow with -use_wallclock_as_timestamps 1
  dshow_buf10   dshow with audio_buffer_size 10
  split_udp     a second ffmpeg captures dshow and sends AAC over local UDP (mpegts);
                the main ffmpeg reads that stream, so the device read is in another process
  video_split   the reverse: a capture process grabs the screen and encodes H.264 (live settings)
                to local UDP; the main ffmpeg copies that video and adds dshow sound. Its dup count
                is the capture process's own (from its progress file)

Output: one JSON line per variant (no secrets: local files only).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuneural.stream import StreamSettings, output_args  # noqa: E402

FF = os.environ.get("FFMPEG_BIN", "ffmpeg")


def run(name, inputs, seconds, out_dir, pre=None):
    s = StreamSettings()
    prog = out_dir / f"{name}.progress"
    dest = out_dir / f"{name}.flv"
    args = [FF, "-hide_banner", "-nostats", "-loglevel", "error", "-progress", str(prog), "-stats_period", "1"]
    args += inputs + output_args(s) + ["-t", str(seconds), "-f", "flv", "-y", str(dest)]
    helper = None
    if pre:
        helper = subprocess.Popen(pre, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        time.sleep(2)
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True, timeout=seconds + 60)
    if helper:
        helper.kill()
    p = {}
    if prog.exists():
        for line in prog.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                p[k.strip()] = v.strip()
    fr, du = int(p.get("frame", 0) or 0), int(p.get("dup_frames", 0) or 0)
    rec = {"variant": name, "rc": r.returncode, "frames": fr, "dup": du, "dup_share": round(du / fr, 3) if fr else None,
           "drop": int(p.get("drop_frames", 0) or 0), "speed": p.get("speed"), "wall_s": round(time.time() - t0, 1),
           "err": r.stderr.strip()[-200:]}
    print(json.dumps(rec), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-device", required=True)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--out", default="dup_exp")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    dev = a.audio_device
    v = ["-f", "gdigrab", "-framerate", "30", "-draw_mouse", "0", "-i", "desktop"]
    ds = ["-f", "dshow", "-rtbufsize", "64M"]
    res = [
        run("silent", v + ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"], a.seconds, out),
        run("dshow", v + ds + ["-audio_buffer_size", "50", "-i", f"audio={dev}"], a.seconds, out),
        # dshow_wall 0.573, dshow_buf10 0.407, split_udp 0.431 in stream-test 47877106133 (not repeated)
    ]
    # video_split: the capture process's progress is what matters (the mux copies video)
    s_ = StreamSettings()
    vprog = out / "video_split_capture.progress"
    enc = output_args(s_)
    # video-only part of the live encoding (drop the audio map / filters / codec args)
    vi = enc.index("-af")
    venc = ["-map", "0:v:0"] + enc[enc.index("-vf"):vi]
    cap = [FF, "-hide_banner", "-loglevel", "error", "-progress", str(vprog), "-stats_period", "1"] + v + venc + \
        ["-f", "mpegts", "udp://127.0.0.1:50410?pkt_size=1316"]
    mux_in = ["-i", "udp://127.0.0.1:50410?fifo_size=1000000&overrun_nonfatal=1"] + ds + \
        ["-audio_buffer_size", "50", "-i", f"audio={dev}"]
    capp = subprocess.Popen(cap, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    time.sleep(2)
    dest = out / "video_split.flv"
    m = subprocess.run([FF, "-hide_banner", "-loglevel", "error"] + mux_in +
                       ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", "aresample=48000:async=1",
                        "-c:a", "aac", "-profile:a", "aac_low", "-b:a", "128k", "-ar", "48000", "-ac", "2",
                        "-t", str(a.seconds), "-f", "flv", "-y", str(dest)], capture_output=True, text=True,
                       timeout=a.seconds + 60)
    capp.kill()
    p = {}
    if vprog.exists():
        for line in vprog.read_text().splitlines():
            if "=" in line:
                k, v_ = line.split("=", 1)
                p[k.strip()] = v_.strip()
    fr, du = int(p.get("frame", 0) or 0), int(p.get("dup_frames", 0) or 0)
    rec = {"variant": "video_split", "rc": m.returncode, "capture_frames": fr, "dup": du,
           "dup_share": round(du / fr, 3) if fr else None, "capture_speed": p.get("speed"), "err": m.stderr.strip()[-200:]}
    try:
        from cuneural.stream import validate_file
        rec["validate"] = validate_file(str(dest), s_)["checks"]
    except Exception as e:  # noqa: BLE001
        rec["validate"] = str(e)[:100]
    print(json.dumps(rec), flush=True)
    res.append(rec)
    q = subprocess.run([FF, "-hide_banner", "-h", "full"], capture_output=True, text=True).stdout
    print(json.dumps({"queue_options": [l.strip()[:120] for l in q.splitlines() if "queue" in l.lower()][:12]}))
    (out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
