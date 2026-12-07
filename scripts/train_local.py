"""Run bounded CUNeural training sessions on an interactive Windows desktop."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/cu-1.0.1-windows-exploration.json"


def checkpoint_steps(checkpoint):
    from zipfile import ZipFile

    with ZipFile(checkpoint) as archive:
        return int(json.loads(archive.read("data"))["num_timesteps"])


def install_seed(source, target):
    if target.exists():
        return
    if source is None:
        raise ValueError("Supply --checkpoint for the first session.")
    metadata = source.with_suffix(".json")
    checkpoint_steps(source)
    metadata.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        staged = Path(folder) / "latest.zip"
        shutil.copyfile(source, staged)
        shutil.copyfile(metadata, target.with_suffix(".json"))
        os.replace(staged, target)


def prepare_game_profile(out, allow_existing):
    import winreg

    profile = Path(os.environ["USERPROFILE"]) / "AppData/LocalLow/Orsoniks/CasualtiesUnknown"
    registry = r"Software\Orsoniks\CasualtiesUnknown"
    marker = out / "game_profile.json"
    if marker.is_file() and json.loads(marker.read_text()) == str(profile):
        return
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, registry):
            has_registry = True
    except FileNotFoundError:
        has_registry = False
    if profile.exists() or has_registry:
        if not allow_existing:
            raise ValueError("This Windows account already has C:U data. "
                             "Use a separate Windows account or explicitly allow a backed-up profile.")
        backup = Path(tempfile.mkdtemp(prefix="pre-training-profile-", dir=out))
        if profile.exists():
            shutil.copytree(profile, backup / "LocalLow")
        if has_registry:
            subprocess.run(["reg.exe", "export", "HKCU\\" + registry, str(backup / "preferences.reg")],
                           check=True, stdout=subprocess.DEVNULL)
        print(f"Backed up existing C:U data: {backup}", flush=True)
    marker.write_text(json.dumps(str(profile)), encoding="utf-8")


class GameCrash(RuntimeError):
    """The launched game process exited with an error."""


def check_game_exit(game):
    code = game.poll()
    if code == 0:
        raise RuntimeError("C:U was closed. Training stopped.")
    if code is not None:
        raise GameCrash(f"C:U exited with code {code}.")


def train_chunk(exe, out, checkpoint, steps, deadline, save_every, device, ppo_overrides, guard_red_progress):
    from cuneural.backends import RESET_TIMEOUT_EXIT, ResetTimeout
    from cuneural.windows_display import require_foreground

    game = subprocess.Popen(
        [str(exe), "-screen-fullscreen", "1", "-screen-width", "1024", "-screen-height", "768"],
        cwd=exe.parent,
    )
    try:
        startup_deadline = min(deadline, time.monotonic() + 60)
        while game.poll() is None:
            try:
                require_foreground(game.pid)
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(str(exe), 0)
                if time.monotonic() >= startup_deadline:
                    raise
                time.sleep(0.5)
        check_game_exit(game)
        remaining = max(0.01, deadline - time.monotonic())
        command = [
            sys.executable, "-m", "cuneural.cli", "train", "--rolling", "--config", str(PROFILE),
            "--out", str(out), "--checkpoint", str(checkpoint), "--device", device,
            "--steps", str(steps), "--seconds", str(max(0.01, remaining - 5)), "--save-every", str(save_every),
        ]
        if ppo_overrides:
            command += ["--ppo-overrides", str(ppo_overrides)]
        if guard_red_progress:
            command.append("--guard-red-progress")
        try:
            subprocess.run(command, cwd=ROOT, env={**os.environ, "CUNEURAL_GAME_PID": str(game.pid)},
                           timeout=remaining, check=True)
        except subprocess.CalledProcessError as error:
            check_game_exit(game)
            if error.returncode == RESET_TIMEOUT_EXIT:
                raise ResetTimeout("Gameplay could not be recognized after startup.") from error
            raise
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            # A forcibly stopped worker cannot finish its own input cleanup.
            import pyautogui

            pyautogui.FAILSAFE = False
            for key in ("a", "d", "space", "esc"):
                pyautogui.keyUp(key, _pause=False)
            pyautogui.mouseUp(button="left", _pause=False)
            raise
    finally:
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=10)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-exe", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/local-exploration")
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--chunk-steps", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, help="Optional additional step budget for this invocation.")
    parser.add_argument("--save-every", type=int, default=256)
    parser.add_argument("--ppo-overrides", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-existing-profile", action="store_true",
                        help="Back up existing C:U user data and allow training on this account.")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Run this launcher from an interactive Windows desktop.")
    import msvcrt

    import psutil

    from cuneural.cli import fingerprint, load_ppo_overrides
    from cuneural.exploration import with_red_progress_guard

    if args.ppo_overrides:
        args.ppo_overrides = args.ppo_overrides.resolve(strict=True)
        load_ppo_overrides(args.ppo_overrides)
    config = json.loads(PROFILE.read_text())
    rollout = config["ppo"]["n_steps"]
    budgets = [args.chunk_steps, args.save_every]
    if args.max_steps is not None:
        budgets.append(args.max_steps)
    if not math.isfinite(args.hours) or args.hours <= 0 or any(n < rollout or n % rollout for n in budgets):
        parser.error(f"Supply positive hours and step budgets in multiples of {rollout}.")
    exe = args.game_exe.resolve(strict=True)
    if exe.suffix.lower() != ".exe" or not exe.is_file():
        parser.error("--game-exe must name the extracted Windows game executable.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.zip"
    metadata = {"backend": "vision", "stage": config["stage"], "model": "cnn",
                "profile_sha256": fingerprint(config, PROFILE.parent)}
    guarded = {**metadata, "profile_sha256": fingerprint(with_red_progress_guard(config), PROFILE.parent)}
    deadline = time.monotonic() + args.hours * 3600
    with (out / "session.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.error("A trainer already owns this output folder.")
        if any((process.info["name"] or "").casefold() == exe.name.casefold()
               for process in psutil.process_iter(["name"])):
            parser.error("Close any running C:U game before starting local training.")
        candidate = checkpoint if checkpoint.is_file() else args.checkpoint
        candidate_metadata = json.loads(candidate.with_suffix(".json").read_text()) if candidate else None
        if candidate_metadata not in (metadata, guarded):
            parser.error("Use the CNN checkpoint and matching JSON from the exploration run.")
        args.guard_red_progress = candidate_metadata == guarded
        prepare_game_profile(out, args.allow_existing_profile)
        install_seed(args.checkpoint, checkpoint)
        train_sessions(exe, out, checkpoint, deadline, args, rollout)


def train_sessions(exe, out, checkpoint, deadline, args, rollout):
    from cuneural.backends import ResetTimeout

    start = current = checkpoint_steps(checkpoint)
    empty_chunks = 0
    while deadline - time.monotonic() >= 30:
        steps = args.chunk_steps
        if args.max_steps is not None:
            available = args.max_steps - (current - start)
            if available < rollout:
                break
            steps = min(steps, available // rollout * rollout)
        print(f"Training from step {current}, chunk budget {steps}.", flush=True)
        started = time.monotonic()
        reason = "chunk_complete"
        summary = {}
        try:
            train_chunk(
                exe, out, checkpoint, steps, deadline, args.save_every, args.device,
                args.ppo_overrides, args.guard_red_progress,
            )
            summary = json.loads((out / "training_summary.json").read_text())
            if summary["capture_lost"]:
                reason = "capture_lost"
        except subprocess.TimeoutExpired:
            reason = "deadline"
        except (GameCrash, ResetTimeout) as error:
            reason = "reset_timeout" if isinstance(error, ResetTimeout) else "game_crash"
            print(error, flush=True)
        saved = checkpoint_steps(checkpoint)
        entry = {
            "from_step": current, "saved_step": saved,
            "capture_lost": reason == "capture_lost",
            "optimizer_epochs": summary.get("completed_optimizer_epochs"),
            "reason": reason, "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        with (out / "sessions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)
        empty_chunks = 0 if saved > current else empty_chunks + 1
        current = saved
        if reason == "deadline":
            break
        if empty_chunks >= 2:
            raise RuntimeError("Two consecutive sessions produced no optimizer update.")
    print(f"Saved checkpoint at step {current}: {checkpoint}", flush=True)



if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        print("Stopped. The most recent completed checkpoint is available for resume.", flush=True)
        sys.exit(130)
