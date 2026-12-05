"""Check that a replay contains the requested amount of H.264 video."""
import json
import subprocess
import sys
from pathlib import Path


def main(folder, expected_seconds):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,nb_frames:format=duration", "-of", "json",
        str(folder / "play.mp4"),
    ], text=True)
    report = json.loads(output)
    streams = report["streams"]
    actual = float(report["format"]["duration"])
    if not streams or streams[0]["codec_name"] != "h264" or actual < expected_seconds - 0.5:
        raise RuntimeError(f"Replay failed verification: requested {expected_seconds}s, encoded {actual}s.")
    report["requested_seconds"] = expected_seconds
    (folder / "video.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), float(sys.argv[2]))
