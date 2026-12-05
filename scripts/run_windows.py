"""Run the unmodified Windows build on an interactive Actions desktop."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from mss import MSS


def run(*args):
    subprocess.run(args, check=True)


def capture(output, desktop):
    frame = np.asarray(desktop.grab(desktop.monitors[1]))[:, :, :3].copy()
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError("Could not save the Windows desktop capture.")
    return frame


def main():
    import pyautogui

    pyautogui.FAILSAFE = False
    root = Path("private/game").resolve()
    game = (root / (os.environ.get("GAME_EXE") or "Casualties Unknown/CasualtiesUnknown.exe")).resolve()
    if not game.is_relative_to(root) or not game.is_file():
        raise FileNotFoundError("Game executable is missing from the verified ZIP.")
    out = Path("runs/vision")
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ["MODE"]
    model = os.environ["MODEL"]
    steps, seconds, duration = (
        int(os.environ[key]) for key in ("TRAIN_STEPS", "TRAIN_SECONDS", "RECORD_SECONDS")
    )
    if not (1 <= steps <= 1_000_000 and 1 <= seconds <= 900 and 1 <= duration <= 600):
        raise ValueError("Actions input outside the permitted bounds.")
    process = subprocess.Popen([
        str(game), "-screen-fullscreen", "1", "-screen-width", "1024", "-screen-height", "768",
    ], cwd=game.parent)
    try:
        if mode == "calibrate-windows":
            with MSS() as desktop:
                time.sleep(25)
                if process.poll() is not None:
                    raise RuntimeError(f"Game exited during startup (code {process.returncode}).")
                before = capture(out / "launch.png", desktop)
                pyautogui.moveTo(before.shape[1] // 2, before.shape[0] // 2)
                pyautogui.mouseDown()
                time.sleep(0.4)
                pyautogui.mouseUp()
                time.sleep(12)
                after = capture(out / "after-click.png", desktop)
                changed = float(np.mean(np.max(cv2.absdiff(before, after), axis=2) > 24))
                pyautogui.keyDown("esc")
                time.sleep(0.3)
                pyautogui.keyUp("esc")
                time.sleep(8)
                capture(out / "menu.png", desktop)
                actions = json.loads(os.environ.get("CALIBRATION_ACTIONS") or "[]")
                if not isinstance(actions, list) or len(actions) > 8:
                    raise ValueError("Calibration accepts up to eight click/key actions.")
                for index, action in enumerate(actions, start=1):
                    delay = float(action.get("wait", 3))
                    if not 0 <= delay <= 25:
                        raise ValueError("Calibration wait must be between 0 and 25 seconds.")
                    if "click" in action:
                        x, y = action["click"]
                        if not (0 < x < before.shape[1] and 0 < y < before.shape[0]):
                            raise ValueError("Calibration click outside the capture region.")
                        pyautogui.moveTo(x, y)
                        pyautogui.mouseDown()
                        time.sleep(0.3)
                        pyautogui.mouseUp()
                    elif "key" in action:
                        key = action["key"]
                        if key not in pyautogui.KEYBOARD_KEYS:
                            raise ValueError("Unknown calibration key.")
                        pyautogui.keyDown(key)
                        time.sleep(0.3)
                        pyautogui.keyUp(key)
                    time.sleep(delay)
                    capture(out / f"step-{index:02d}.png", desktop)
                (out / "calibration.json").write_text(json.dumps({
                    "changed_pixel_fraction": changed, "display": list(before.shape[:2][::-1]),
                }, indent=2))
            return
        base = (
            sys.executable, "-m", "cuneural.cli", "{command}", "--config", "private/profile/vision.json",
            "--out", str(out), "--model", model,
        )

        def cli(command, *options):
            run(*(command if item == "{command}" else item for item in base), *options)

        cli("preflight")
        resume = ()
        if os.environ.get("RESUME_RUN"):
            resume = ("--checkpoint", "runs/resume/latest.zip")
        cli("train", "--steps", str(steps), "--seconds", str(seconds), "--save-every", "128", *resume)
        cli("record", "--checkpoint", str(out / "latest.zip"), "--seconds", str(duration))
        ffmpeg = ("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error")
        run(*ffmpeg, "-i", str(out / "capture.avi"), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out / "play.mp4"))
        run(*ffmpeg, "-i", str(out / "play.mp4"), "-vf", "setpts=0.1*PTS", "-r", "15", str(out / "timelapse.mp4"))
        run(sys.executable, "scripts/event_clips.py", str(out))
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main()
