"""Extract bounded clips around recognized deaths or goals in the replay."""
import json
import subprocess
import sys
from pathlib import Path


def main(folder):
    episodes = json.loads((folder / "evaluation.json").read_text())["episodes"]
    events = [row for row in episodes if row["goal"] or row["death_cause"] is not None]
    output = folder / "events"
    output.mkdir(exist_ok=True)
    for index, row in enumerate(events[:10], start=1):
        start = max(0.0, row["record_offset"] - 5)
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.2f}", "-i", str(folder / "play.mp4"), "-t", "7",
            "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            str(output / f"{index:02d}-{'goal' if row['goal'] else 'death'}.mp4"),
        ], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
