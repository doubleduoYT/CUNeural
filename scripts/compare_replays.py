"""Compare CNN PPO action probabilities on frames recovered from recorded play."""
import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from stable_baselines3 import PPO

from cuneural.cli import fingerprint
from cuneural.exploration import with_red_progress_guard


def observations(folder, size, stack, height, width):
    video = cv2.VideoCapture(str(folder / "play.mp4"))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        ok, frame = video.read()
        if not ok or fps <= 0 or frame.shape[0] < height or frame.shape[1] != width:
            raise ValueError(f"Unreadable or incompatible replay: {folder}")
        frame_index = 0

        def convert(image):
            gray = cv2.cvtColor(image[:height], cv2.COLOR_BGR2GRAY)
            return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)

        recent = deque([convert(frame)] * stack, maxlen=stack)
        with (folder / "replay_actions.jsonl").open(encoding="utf-8") as log:
            for line in log:
                seconds = json.loads(line)["seconds"]
                yield np.stack(recent)
                # The recorder emits the prior observation until this action's timestamp.
                target = int(seconds * fps) + 1
                while frame_index < target:
                    ok, next_frame = video.read()
                    if not ok:
                        break
                    frame = next_frame
                    frame_index += 1
                recent.append(convert(frame))
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, action="append", type=Path)
    parser.add_argument("replay", nargs="+", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    expected = {
        "backend": "vision", "stage": config["stage"], "model": "cnn",
        "profile_sha256": fingerprint(config, args.config.resolve().parent),
    }
    accepted = [expected]
    if config.get("scenario") == "exploration":
        accepted.append({
            **expected,
            "profile_sha256": fingerprint(with_red_progress_guard(config), args.config.resolve().parent),
        })
    sides = {key: [index for index, action in enumerate(config["actions"]) if key in action.get("keys", [])]
             for key in ("a", "d")}
    if not all(sides.values()) or set(sides["a"]).intersection(sides["d"]):
        parser.error("The profile must have separate A and D actions.")
    torch.set_num_threads(2)
    models = []
    for path in args.checkpoint:
        if json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) not in accepted:
            parser.error(f"Replay profile and checkpoint differ: {path}")
        models.append((path, PPO.load(path, device="cpu")))
    _, _, width, height = config["vision"]["region"]
    for folder in args.replay:
        report = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        if {key: report.get(key) for key in expected} not in accepted:
            parser.error(f"Replay profile differs from the requested configuration: {folder}")
        frames = list(observations(folder, config["frame_size"], config["stack"], height, width))
        if not frames:
            parser.error(f"Replay has no action observations: {folder}")
        inputs = torch.as_tensor(np.stack(frames))
        for path, model in models:
            with torch.inference_mode():
                probabilities = torch.cat([
                    model.policy.get_distribution(batch).distribution.probs for batch in inputs.split(128)
                ])
            left = float(probabilities[:, sides["a"]].sum(dim=1).mean())
            right = float(probabilities[:, sides["d"]].sum(dim=1).mean())
            print(json.dumps({
                "replay": str(folder), "checkpoint": str(path), "observations": len(frames),
                "left_probability": left, "right_probability": right, "right_minus_left": right - left,
            }), flush=True)


if __name__ == "__main__":
    main()
