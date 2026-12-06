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


def train_chunk(exe, out, checkpoint, steps, deadline, save_every, device):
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
                if time.monotonic() >= startup_deadline:
                    raise
                time.sleep(0.5)
        if game.poll() is not None:
            raise RuntimeError(f"C:U exited before training (code {game.returncode}).")
        remaining = max(0.01, deadline - time.monotonic())
        command = [
            sys.executable, "-m", "cuneural.cli", "train", "--rolling", "--config", str(PROFILE),
            "--out", str(out), "--checkpoint", str(checkpoint), "--device", device,
            "--steps", str(steps), "--seconds", str(max(0.01, remaining - 5)), "--save-every", str(save_every),
        ]
        subprocess.run(command, cwd=ROOT, env={**os.environ, "CUNEURAL_GAME_PID": str(game.pid)},
                       timeout=remaining, check=True)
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
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Run this launcher from an interactive Windows desktop.")
    import msvcrt

    from cuneural.cli import fingerprint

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
    deadline = time.monotonic() + args.hours * 3600
    with (out / "session.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.error("A trainer already owns this output folder.")
        candidate = checkpoint if checkpoint.is_file() else args.checkpoint
        if candidate is None or json.loads(candidate.with_suffix(".json").read_text()) != metadata:
            parser.error("Use the CNN checkpoint and matching JSON from the exploration run.")
        install_seed(args.checkpoint, checkpoint)
        start = current = checkpoint_steps(checkpoint)
        empty_chunks = 0
        while (remaining := deadline - time.monotonic()) >= 30:
            steps = args.chunk_steps
            if args.max_steps is not None:
                available = args.max_steps - (current - start)
                if available < rollout:
                    break
                steps = min(steps, available // rollout * rollout)
            print(f"Training from step {current}, chunk budget {steps}.", flush=True)
            try:
                train_chunk(exe, out, checkpoint, steps, deadline, args.save_every, args.device)
            except subprocess.TimeoutExpired:
                current = checkpoint_steps(checkpoint)
                break
            saved = checkpoint_steps(checkpoint)
            summary = json.loads((out / "training_summary.json").read_text())
            entry = {"from_step": current, "saved_step": saved, "capture_lost": summary["capture_lost"],
                     "optimizer_epochs": summary["completed_optimizer_epochs"]}
            with (out / "sessions.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")
            print(json.dumps(entry), flush=True)
            empty_chunks = 0 if saved > current else empty_chunks + 1
            current = saved
            if empty_chunks >= 2:
                raise RuntimeError("Two consecutive sessions produced no optimizer update.")
        print(f"Saved checkpoint at step {current}: {checkpoint}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. The most recent completed checkpoint is available for resume.", flush=True)
        sys.exit(130)
