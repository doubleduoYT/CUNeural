#!/usr/bin/env python3
"""End-to-end launcher self-test (needs a desktop; used in Windows CI).

Drives the real tkinter launcher: fills the form, starts *play* with a given
model on the given config, waits for live step events in the GUI, then presses
emergency stop and checks the child process is gone and a STOP file exists.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.launcher import Launcher  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--algo", default="maskable")
    ap.add_argument("--run-dir", default="runs/launcher_selftest")
    ap.add_argument("--game", default="", help="research-copy game exe (game configs only)")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    app = Launcher()
    for k, v in {"config": a.config, "model": a.model, "algo": a.algo, "mode": "play", "steps": "400",
                 "seconds": "0", "device": "cpu", "game": a.game, "run_dir": a.run_dir}.items():
        app.v[k].set(v)
    app.start()
    steps_seen, t0 = 0, time.time()
    while time.time() - t0 < a.timeout:
        app.update()
        text = app.comp.get("1.0", "end")
        if text.startswith("step "):
            steps_seen = int(text.split()[1])
            if steps_seen >= 20:
                break
        time.sleep(0.05)
    app.emergency()
    time.sleep(1)
    alive = app.proc is not None and app.proc.poll() is None
    stop_file = (Path(a.run_dir) / "STOP").exists()
    game_alive = None
    if a.game and sys.platform == "win32":
        import subprocess
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq " + Path(a.game).name], capture_output=True, text=True).stdout
        game_alive = Path(a.game).name.lower() in out.lower()
    app.destroy()
    ok = steps_seen >= 20 and not alive and stop_file and not game_alive
    print({"steps_shown_in_gui": steps_seen, "child_alive_after_emergency": alive, "game_alive_after_emergency": game_alive,
           "stop_file": stop_file, "ok": ok})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
