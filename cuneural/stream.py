"""Live-stream settings, ffmpeg arguments, secret redaction and output validation.

The stream is a separate process from the game and from training (scripts/stream_supervisor.py):
nothing here imports the game, the bridge or the RL code, and a stream fault never touches them.

YouTube's recommended ingest format is checked by ``validate_file``: H.264 (yuv420p), AAC-LC,
48 kHz stereo, constant frame rate, a key frame every 2 s. The same ``ffmpeg_args`` builder is used
for the live push and for the local validation file, so a passing file means the live encoding
settings are right (it does not prove YouTube accepted the stream).
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass, fields

YOUTUBE_RTMPS = "rtmps://a.rtmps.youtube.com:443/live2/{key}"
YOUTUBE_RTMP = "rtmp://a.rtmp.youtube.com/live2/{key}"
RESOLUTIONS = {(1280, 720), (854, 480), (1920, 1080), (640, 360)}


@dataclass
class StreamSettings:
    width: int = 1280
    height: int = 720
    fps: int = 30
    video_kbps: int = 2500
    keyframe_s: float = 2.0
    audio: str = "game"          # game | silent
    audio_kbps: int = 128
    audio_rate: int = 48000
    # veryfast, as OBS uses for YouTube. ultrafast silently produced Constrained Baseline despite
    # -profile:v high (no CABAC / 8x8 transform), found by an ingest analysis (stream-test 47885037502)
    # while YouTube showed a good connection but no picture. veryfast costs about 2.3x ultrafast's CPU.
    preset: str = "veryfast"

    @classmethod
    def from_control(cls, control: dict, base: "StreamSettings | None" = None) -> "StreamSettings":
        """Apply the owner-editable fields of stream-control.json, rejecting unsafe values."""
        s = asdict(base or cls())
        for k in ("width", "height", "fps", "video_kbps", "audio_kbps"):
            if k in control:
                s[k] = int(control[k])
        if "preset" in control:
            s["preset"] = str(control["preset"])
        if "audio" in control:
            s["audio"] = "silent" if str(control["audio"]).lower() in ("silent", "off", "false", "0") else "game"
        out = cls(**{f.name: s[f.name] for f in fields(cls)})
        out.check()
        return out

    def check(self):
        if (self.width, self.height) not in RESOLUTIONS:
            raise ValueError(f"resolution {self.width}x{self.height} not in {sorted(RESOLUTIONS)}")
        if self.fps not in (24, 25, 30, 60):
            raise ValueError("fps must be 24, 25, 30 or 60")
        if not 500 <= self.video_kbps <= 9000:
            raise ValueError("video_kbps must be 500..9000")
        if not 64 <= self.audio_kbps <= 320:
            raise ValueError("audio_kbps must be 64..320")
        if self.preset not in ("ultrafast", "superfast", "veryfast"):
            raise ValueError("preset must be ultrafast, superfast or veryfast")
        if self.audio not in ("game", "silent"):
            raise ValueError("audio must be game or silent")

    @property
    def gop(self) -> int:
        return int(round(self.fps * self.keyframe_s))


def video_input_args(video: str, settings: StreamSettings) -> list[str]:
    """video: 'desktop' (Windows screen, gdigrab) or 'test' (synthetic, for mock tests)."""
    if video == "desktop":
        return ["-f", "gdigrab", "-framerate", str(settings.fps), "-draw_mouse", "0", "-i", "desktop"]
    if video == "test":
        return ["-re", "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate={settings.fps}"]
    raise ValueError(video)


def audio_input_args(video: str, audio_device: str | None, settings: StreamSettings) -> list[str]:
    if settings.audio == "game" and audio_device and audio_device.startswith("lavfi:"):
        # synthetic sound device for mock tests (e.g. "lavfi:sine=frequency=440")
        return ["-re", "-f", "lavfi", "-i", audio_device[len("lavfi:"):] + f":sample_rate={settings.audio_rate}"]
    if settings.audio == "game" and audio_device:
        # small capture buffer: with the default, dshow's blocking reads throttled the screen capture
        # to about 8 fps (attempt 4: 78 % duplicated frames)
        return ["-f", "dshow", "-audio_buffer_size", "50", "-rtbufsize", "64M", "-i", f"audio={audio_device}"]
    if settings.audio == "game" and video == "test":
        return ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={settings.audio_rate}"]
    return ["-f", "lavfi", "-i", f"anullsrc=channel_layout=stereo:sample_rate={settings.audio_rate}"]


def input_args(video: str, audio_device: str | None, settings: StreamSettings) -> list[str]:
    return video_input_args(video, settings) + audio_input_args(video, audio_device, settings)


def video_out_args(settings: StreamSettings) -> list[str]:
    w, h, g = settings.width, settings.height, settings.gop
    return [
        "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
        "-c:v", "libx264", "-preset", settings.preset, "-tune", "zerolatency", "-profile:v", "high",
        "-x264-params", "nal-hrd=cbr",
        "-b:v", f"{settings.video_kbps}k", "-maxrate", f"{settings.video_kbps}k",
        "-bufsize", f"{2 * settings.video_kbps}k",
        "-r", str(settings.fps), "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
        "-g", str(g), "-keyint_min", str(g), "-sc_threshold", "0",
        "-force_key_frames", f"expr:gte(t,n_forced*{settings.keyframe_s})",
    ]


def audio_out_args(settings: StreamSettings) -> list[str]:
    return ["-af", f"aresample={settings.audio_rate}:async=1",
            "-c:a", "aac", "-profile:a", "aac_low", "-b:a", f"{settings.audio_kbps}k",
            "-ar", str(settings.audio_rate), "-ac", "2"]


def output_args(settings: StreamSettings) -> list[str]:
    return ["-map", "0:v:0", "-map", "1:a:0"] + video_out_args(settings) + audio_out_args(settings)


def _dest_args(dest: str) -> list[str]:
    if dest.startswith(("rtmp://", "rtmps://")):
        return ["-f", "flv", "-flvflags", "no_duration_filesize", dest]
    if dest.endswith(".flv"):
        return ["-f", "flv", "-y", dest]
    return ["-y", dest]


def split_args(video: str, audio_device: str, settings: StreamSettings, dest: str, port: int,
               capture_progress: str, progress: str = "pipe:1", seconds: float | None = None):
    """Game sound without starving the screen grab: two processes.

    With a live sound input in the same ffmpeg as gdigrab, 52-78 % of video frames were duplicates
    (attempt 5 preflight; stream-test 47877106133, also with the sound read in another process).
    Here the capture process only grabs and encodes the screen (live video settings) to local UDP,
    and the mux process copies that video and adds the encoded sound (stream-test 47878094297:
    0 % duplicates, all 9 ingest checks pass).
    """
    import os
    ff = os.environ.get("FFMPEG_BIN", "ffmpeg")
    udp = f"udp://127.0.0.1:{port}"
    cap = [ff, "-hide_banner", "-nostats", "-loglevel", "error", "-progress", capture_progress, "-stats_period", "1"]
    cap += video_input_args(video, settings)
    cap += ["-map", "0:v:0"] + video_out_args(settings) + ["-f", "mpegts", f"{udp}?pkt_size=1316"]
    mux = [ff, "-hide_banner", "-nostats", "-loglevel", "warning", "-progress", progress, "-stats_period", "1",
           "-i", f"{udp}?fifo_size=1000000&overrun_nonfatal=1"]
    mux += audio_input_args(video, audio_device, settings)
    mux += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"] + audio_out_args(settings)
    if seconds:
        mux += ["-t", str(seconds)]
    return cap, mux + _dest_args(dest)


def ffmpeg_args(video: str, audio_device: str | None, settings: StreamSettings, dest: str,
                progress: str = "pipe:1", seconds: float | None = None) -> list[str]:
    import os
    args = [os.environ.get("FFMPEG_BIN", "ffmpeg"), "-hide_banner", "-nostats", "-loglevel", "warning", "-progress", progress, "-stats_period", "1"]
    args += input_args(video, audio_device, settings) + output_args(settings)
    if seconds:
        args += ["-t", str(seconds)]
    return args + _dest_args(dest)


class Redactor:
    """Removes secrets (the stream key, tokens) from any text before it is logged or saved."""

    def __init__(self, *secrets: str):
        self.secrets = [s for s in secrets if s and len(s) >= 4]

    def __call__(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "<redacted>")
        # belt and braces: anything after /live2/ in a URL
        return re.sub(r"(/live2/)[^\s'\"]+", r"\1<redacted>", text)


def probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                         capture_output=True, text=True, timeout=60)
    return json.loads(out.stdout or "{}")


def keyframe_times(path: str) -> list[float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
                          "-show_entries", "frame=pts_time", "-of", "csv=p=0", path],
                         capture_output=True, text=True, timeout=120)
    vals = [x.strip().strip(",") for x in out.stdout.split()]
    return [float(x) for x in vals if x not in ("", "N/A")]


def full_decode(path: str) -> tuple[bool, str]:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"],
                         capture_output=True, text=True, timeout=600)
    return out.returncode == 0 and not out.stderr.strip(), out.stderr.strip()[:500]


def validate_file(path: str, settings: StreamSettings) -> dict:
    """Check a file made with ffmpeg_args against the YouTube ingest requirements."""
    info = probe(path)
    st = info.get("streams") or []
    v = next((s for s in st if s.get("codec_type") == "video"), {})
    a = next((s for s in st if s.get("codec_type") == "audio"), {})
    kf = keyframe_times(path)
    gaps = [round(b - a_, 3) for a_, b in zip(kf, kf[1:])]
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    ok_decode, err = full_decode(path)
    checks = {
        "video_h264": v.get("codec_name") == "h264",
        "video_high_profile": v.get("profile") == "High",
        "yuv420p": v.get("pix_fmt") == "yuv420p",
        "resolution": (v.get("width"), v.get("height")) == (settings.width, settings.height),
        "fps": abs(fps - settings.fps) < 0.05,
        "keyframe_2s": bool(gaps) and all(abs(g - settings.keyframe_s) <= 0.05 for g in gaps),
        "audio_aac_lc": a.get("codec_name") == "aac" and a.get("profile") == "LC",
        "audio_48k": str(a.get("sample_rate")) == str(settings.audio_rate),
        "audio_stereo": a.get("channels") == 2,
        "full_decode": ok_decode,
    }
    return {"ok": all(checks.values()), "checks": checks, "fps": round(fps, 3), "keyframe_gaps": gaps[:20],
            "duration": float((info.get("format") or {}).get("duration") or 0), "decode_error": err}
