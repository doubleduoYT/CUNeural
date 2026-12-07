"""Run the unmodified Windows build on an interactive Actions desktop."""
import json
import os
import re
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

    from cuneural.windows_display import require_foreground

    pyautogui.FAILSAFE = False
    root = Path("private/game").resolve()
    game = (root / (os.environ.get("GAME_EXE") or "Casualties Unknown/CasualtiesUnknown.exe")).resolve()
    if not game.is_relative_to(root) or not game.is_file():
        raise FileNotFoundError("Game executable is missing from the verified ZIP.")
    out = Path(os.environ.get("CUNEURAL_RECORD_OUT", "runs/vision"))
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ["MODE"]
    model = os.environ["MODEL"]
    steps, seconds, duration = (
        int(os.environ[key]) for key in ("TRAIN_STEPS", "TRAIN_SECONDS", "RECORD_SECONDS")
    )
    if not (1 <= steps <= 1_000_000 and 1 <= seconds <= 900 and 1 <= duration <= 600):
        raise ValueError("Actions input outside the permitted bounds.")
    wide_probe = mode == "calibrate-windows" and os.environ.get("WIDESCREEN_PROBE") == "true"
    display = (
        ("-screen-fullscreen", "0", "-screen-width", "960", "-screen-height", "540") if wide_probe
        else ("-screen-fullscreen", "1", "-screen-width", "1024", "-screen-height", "768")
    )
    def launch():
        process = subprocess.Popen([str(game), *display], cwd=game.parent)
        os.environ["CUNEURAL_GAME_PID"] = str(process.pid)
        return process

    process = launch()
    try:
        if mode == "calibrate-windows":
            with MSS() as desktop:
                time.sleep(25)
                if process.poll() is not None:
                    raise RuntimeError(f"Game exited during startup (code {process.returncode}).")
                require_foreground(process.pid)
                before = capture(out / "launch.png", desktop)
                pyautogui.moveTo(before.shape[1] // 2, before.shape[0] // 2)
                pyautogui.mouseDown()
                time.sleep(0.4)
                pyautogui.mouseUp()
                time.sleep(12)
                require_foreground(process.pid)
                after = capture(out / "after-click.png", desktop)
                changed = float(np.mean(np.max(cv2.absdiff(before, after), axis=2) > 24))
                pyautogui.keyDown("esc")
                time.sleep(0.3)
                pyautogui.keyUp("esc")
                time.sleep(8)
                require_foreground(process.pid)
                capture(out / "menu.png", desktop)
                actions = json.loads(os.environ.get("CALIBRATION_ACTIONS") or "[]")
                if not isinstance(actions, list) or len(actions) > 8:
                    raise ValueError("Calibration accepts up to eight click/key actions.")
                for index, action in enumerate(actions, start=1):
                    require_foreground(process.pid)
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
                    require_foreground(process.pid)
                    capture(out / f"step-{index:02d}.png", desktop)
                folder = Path(os.environ["USERPROFILE"]) / "AppData/LocalLow/Orsoniks/CasualtiesUnknown"
                log = folder / "Player.log"
                exceptions = []
                if log.is_file():
                    content = log.read_text(encoding="utf-8", errors="replace")
                    exceptions = sorted(set(re.findall(r"^([A-Za-z.]+Exception):", content, re.MULTILINE)))
                diagnostics = {
                    "changed_pixel_fraction": changed, "display": list(before.shape[:2][::-1]),
                    "exception_types": exceptions,
                }
                print(json.dumps(diagnostics), flush=True)
                (out / "calibration.json").write_text(json.dumps(diagnostics, indent=2))
            return
        tutorial = Path("configs/cu-1.0.1-windows-training.json")
        scenario = os.environ.get("SCENARIO")
        guarded = scenario in {"exploration-guarded", "exploration-guarded-eval"}
        evaluation_only = scenario in {"exploration-eval", "exploration-guarded-eval"}
        exploration = guarded or evaluation_only or scenario == "exploration"
        expedition = exploration or scenario == "expedition"
        profile = Path("private/profile/vision.json")
        if not profile.is_file():
            if profile.parent.exists():
                raise FileNotFoundError("Profile ZIP must contain vision.json at its root.")
            profile = Path("configs/cu-1.0.1-windows-expedition.json") if expedition else tutorial
            if exploration:
                profile = Path("configs/cu-1.0.1-windows-exploration.json")

        if evaluation_only and not guarded:
            from cuneural.cli import fingerprint
            from cuneural.exploration import with_red_progress_guard

            config = json.loads(profile.read_text(encoding="utf-8"))
            checkpoint_manifest = Path(os.environ["CUNEURAL_CHECKPOINT"]).with_suffix(".json")
            checkpoint_metadata = json.loads(checkpoint_manifest.read_text(encoding="utf-8"))
            guarded = checkpoint_metadata["profile_sha256"] == fingerprint(
                with_red_progress_guard(config), profile.parent,
            )

        base = (
            sys.executable, "-m", "cuneural.cli", "{command}", "--config", str(profile),
            "--out", str(out), "--model", model,
            *(("--guard-red-progress",) if guarded else ()),
        )

        def cli(command, *options):
            run(*(command if item == "{command}" else item for item in base), *options)

        def wait_for_game():
            deadline = time.monotonic() + 60
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Game exited during startup (code {process.returncode}).")
                try:
                    require_foreground(process.pid)
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.5)
                else:
                    break

        wait_for_game()
        cli("preflight")
        resume = ()
        if os.environ.get("RESUME_RUN"):
            resume = ("--checkpoint", "runs/resume/latest.zip")
        if evaluation_only:
            checkpoint = os.environ["CUNEURAL_CHECKPOINT"]
            cli("record", "--checkpoint", checkpoint, "--single-episode", "--seconds", str(duration))
        elif exploration:
            cli("train", "--steps", str(steps), "--seconds", str(seconds), "--save-every", "128", *resume)
            process.terminate()
            process.wait(timeout=10)
            process = launch()
            wait_for_game()
            cli("record", "--checkpoint", str(out / "latest.zip"), "--single-episode", "--seconds", str(duration))
        elif expedition:
            if not resume:
                raise ValueError("Expedition recording requires the source training run ID.")
            cli("record", *resume, "--checkpoint-profile", str(tutorial), "--single-episode", "--seconds", str(duration))
        else:
            cli("train", "--steps", str(steps), "--seconds", str(seconds), "--save-every", "128", *resume)
            cli("record", "--checkpoint", str(out / "latest.zip"), "--seconds", str(duration))
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)

    ffmpeg = ("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error")
    codec = ("-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p")
    run(*ffmpeg, "-i", str(out / "capture.avi"), *codec, str(out / "play.mp4"))
    verified_duration = duration
    if expedition or exploration:
        episode = json.loads((out / "evaluation.json").read_text())["episodes"][0]
        if episode["terminal"]:
            verified_duration = min(duration, episode["seconds"])
    run(sys.executable, "scripts/verify_replay.py", str(out), str(verified_duration))
    run(*ffmpeg, "-i", str(out / "play.mp4"), "-vf", "setpts=0.1*PTS", "-r", "15", *codec, str(out / "timelapse.mp4"))
    run(sys.executable, "scripts/event_clips.py", str(out))


if __name__ == "__main__":
    main()
