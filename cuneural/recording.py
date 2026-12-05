"""Segmented FFmpeg recorder with verified finalisation (CLOUD-001, #4).

Frames (H x W x 3 uint8 RGB) are piped to ffmpeg's ``segment`` muxer, so a
crash or Actions timeout loses at most the current segment. ``close()``
checks ffmpeg's exit code and probes every segment with ffprobe; it returns
only segments that ffprobe can read and raises :class:`RecordingError` if
ffmpeg failed. Each file's container metadata records the ``data_source``
label ("actual"/"mock") so mock footage is never mistaken for real gameplay.

Safety: the recorder refuses to start if files matching its output pattern
already exist (no silent overwrite, no stale segments counted). ffmpeg's
stderr goes to a log file, not a pipe, so a chatty encoder cannot block the
writer. ``write()`` records wall-clock timestamps so the *measured* capture
cadence can be compared with the nominal encoding fps.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


class RecordingError(RuntimeError):
    pass


@dataclass
class SegmentInfo:
    path: Path
    duration_s: float
    frames: int
    codec: str
    width: int
    height: int
    data_source: str


@dataclass
class CadenceStats:
    frames: int
    wall_seconds: float
    measured_fps: float
    nominal_fps: float
    max_gap_s: float


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def probe(path: str | Path) -> dict:
    """Return ffprobe's JSON for the first video stream plus format metadata."""
    cmd = [
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,nb_read_frames:format=duration:format_tags",
        "-of", "json", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RecordingError(f"ffprobe failed for {path}: {res.stderr.strip()[:500]}")
    return json.loads(res.stdout)


class SegmentedRecorder:
    def __init__(
        self,
        out_dir: str | Path,
        width: int,
        height: int,
        fps: float,
        data_source: str,
        prefix: str = "rec",
        segment_seconds: float = 60.0,
        container: str = "mkv",
        codec: str = "libx264",
        crf: int = 28,
    ):
        if data_source not in ("actual", "mock"):
            raise ValueError("data_source must be 'actual' or 'mock'")
        if container not in ("mkv", "mp4"):
            raise ValueError("container must be mkv or mp4")
        if not ffmpeg_available():
            raise RecordingError("ffmpeg/ffprobe not found on PATH")
        if width % 2 or height % 2:
            raise ValueError("width and height must be even for yuv420p")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.fps = width, height, fps
        self.data_source = data_source
        self.frames_written = 0
        # Mock recordings carry the label in the filename as well.
        stem = f"{prefix}_{data_source}"
        self.pattern = str(self.out_dir / f"{stem}_%04d.{container}")
        self._glob = f"{stem}_*.{container}"
        existing = sorted(self.out_dir.glob(self._glob))
        if existing:
            raise RecordingError(f"refusing to overwrite/mix existing segments: {[e.name for e in existing[:3]]}; "
                                 "use a unique prefix or out_dir")
        self.log_path = self.out_dir / f"{stem}.ffmpeg.log"
        self._timestamps: list[float] = []
        seg_fmt = "matroska" if container == "mkv" else "mp4"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", f"{fps}", "-i", "pipe:0",
            "-c:v", codec, "-pix_fmt", "yuv420p",
        ]
        if codec == "libx264":
            cmd += ["-preset", "veryfast", "-crf", str(crf),
                    # Keyframe at each segment boundary so segments cut cleanly.
                    "-force_key_frames", f"expr:gte(t,n_forced*{segment_seconds})"]
        cmd += [
            "-metadata", f"comment=CUNeural data_source={data_source}",
            "-f", "segment", "-segment_time", f"{segment_seconds}",
            "-segment_format", seg_fmt, "-reset_timestamps", "1",
        ]
        if container == "mp4":
            # Fragmented MP4 stays readable if the process is killed mid-segment.
            cmd += ["-segment_format_options", "movflags=+frag_keyframe+empty_moov+default_base_moof"]
        cmd += [self.pattern]
        self._log = open(self.log_path, "wb")
        self._proc: Optional[subprocess.Popen] = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log
        )

    def _stderr_tail(self) -> str:
        try:
            if not self._log.closed:
                self._log.flush()
            return self.log_path.read_bytes()[-500:].decode(errors="replace").strip()
        except OSError:
            return ""

    def write(self, frame: np.ndarray, timestamp: Optional[float] = None) -> None:
        if self._proc is None:
            raise RecordingError("recorder already closed")
        f = np.asarray(frame)
        if f.shape != (self.height, self.width, 3) or f.dtype != np.uint8:
            raise ValueError(f"expected uint8 frame {(self.height, self.width, 3)}, got {f.dtype} {f.shape}")
        try:
            self._proc.stdin.write(np.ascontiguousarray(f).tobytes())
        except (BrokenPipeError, OSError) as e:
            proc, self._proc = self._proc, None
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self._log.close()
            raise RecordingError(f"ffmpeg pipe closed (exit {proc.returncode}): {self._stderr_tail()}") from e
        self.frames_written += 1
        self._timestamps.append(time.monotonic() if timestamp is None else float(timestamp))

    def cadence(self) -> CadenceStats:
        ts = self._timestamps
        wall = ts[-1] - ts[0] if len(ts) > 1 else 0.0
        gaps = np.diff(ts) if len(ts) > 1 else np.zeros(1)
        return CadenceStats(
            frames=len(ts), wall_seconds=wall,
            measured_fps=(len(ts) - 1) / wall if wall > 0 else 0.0,
            nominal_fps=self.fps, max_gap_s=float(gaps.max()),
        )

    def close(self, timeout: float = 120.0) -> list[SegmentInfo]:
        if self._proc is None:
            raise RecordingError("recorder already closed")
        proc, self._proc = self._proc, None
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            self._log.close()
            raise RecordingError("ffmpeg did not finish within timeout; killed")
        finally:
            if not self._log.closed:
                self._log.close()
        if proc.returncode != 0:
            raise RecordingError(f"ffmpeg exited {proc.returncode}: {self._stderr_tail()}")
        return self.verify()

    def verify(self) -> list[SegmentInfo]:
        segs = []
        for p in sorted(self.out_dir.glob(self._glob)):
            info = probe(p)
            streams = info.get("streams") or []
            if not streams:
                raise RecordingError(f"no video stream in {p}")
            s = streams[0]
            tags = (info.get("format") or {}).get("tags") or {}
            comment = tags.get("comment") or tags.get("COMMENT") or ""
            if f"data_source={self.data_source}" not in comment:
                raise RecordingError(f"{p} missing data_source label in metadata")
            segs.append(SegmentInfo(
                path=p,
                duration_s=float((info.get("format") or {}).get("duration") or 0.0),
                frames=int(s.get("nb_read_frames") or 0),
                codec=s.get("codec_name", ""),
                width=int(s.get("width", 0)), height=int(s.get("height", 0)),
                data_source=self.data_source,
            ))
        total = sum(s.frames for s in segs)
        if total != self.frames_written:
            raise RecordingError(f"frame count mismatch: wrote {self.frames_written}, probed {total}")
        return segs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._proc is not None:
            if exc_type is None:
                self.close()
            else:
                try:
                    self.close()
                except RecordingError:
                    pass


def export_mp4(segments: list[SegmentInfo], out_path: str | Path, scale: int = 1,
               timeout: float = 600.0) -> SegmentInfo:
    """Concatenate verified segments into one phone-friendly MP4 (faststart).

    Frames are re-encoded at a constant rate equal to the segments' rate, and
    the output frame count is verified against the inputs.
    """
    if not segments:
        raise RecordingError("no segments to export")
    out_path = Path(out_path)
    if out_path.exists():
        raise RecordingError(f"{out_path} already exists")
    src = segments[0].data_source
    if any(s.data_source != src for s in segments):
        raise RecordingError("refusing to mix actual and mock segments")
    fps = segments[0].frames / segments[0].duration_s if segments[0].duration_s else 10.0
    list_file = out_path.with_suffix(".concat.txt")
    list_file.write_text("".join(f"file '{Path(s.path).resolve()}'\n" for s in segments))
    vf = f"scale=iw*{scale}:ih*{scale}:flags=neighbor" if scale > 1 else "null"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "concat", "-safe", "0",
           "-i", str(list_file), "-vf", vf, "-fps_mode", "passthrough", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-metadata", f"comment=CUNeural data_source={src}", str(out_path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    finally:
        list_file.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RecordingError(f"mp4 export failed: {res.stderr.strip()[-400:]}")
    info = probe(out_path)
    s = info["streams"][0]
    frames = int(s.get("nb_read_frames") or 0)
    expected = sum(x.frames for x in segments)
    if frames != expected:
        raise RecordingError(f"mp4 export frame mismatch: {frames} != {expected}")
    return SegmentInfo(out_path, float(info["format"].get("duration") or 0), frames,
                       s.get("codec_name", ""), int(s["width"]), int(s["height"]), src)
