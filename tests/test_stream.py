import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cuneural.stream import Redactor, StreamSettings, ffmpeg_args, validate_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stream_supervisor import classify  # noqa: E402


def test_control_changes_and_rejects_unsafe_values():
    s = StreamSettings.from_control({"audio": "off", "video_kbps": 1500, "width": 854, "height": 480})
    assert (s.audio, s.video_kbps, s.width, s.height) == ("silent", 1500, 854, 480)
    for bad in ({"width": 1000, "height": 700}, {"video_kbps": 50000}, {"fps": 7}):
        with pytest.raises(ValueError):
            StreamSettings.from_control(bad)


def test_args_carry_youtube_ingest_settings_and_no_key_after_redaction():
    key = "abcd-efgh-ijkl-mnop"
    a = ffmpeg_args("desktop", "CABLE Output (VB-Audio Virtual Cable)", StreamSettings(),
                    f"rtmps://a.rtmps.youtube.com:443/live2/{key}")
    j = " ".join(a)
    for frag in ("-c:v libx264", "-pix_fmt yuv420p", "-g 60", "-keyint_min 60", "-sc_threshold 0", "-r 30",
                 "-fps_mode cfr", "-profile:a aac_low", "-ar 48000", "-ac 2", "-f flv", "rtmps://"):
        assert frag in j
    red = Redactor(key)(j)
    assert key not in red and "/live2/<redacted>" in red
    assert key not in Redactor()(f"rtmp://x/live2/{key} failed")      # URL rule alone also hides it


def test_connect_failures_are_classified():
    assert classify("Connection to tcp://1.2.3.4:443 failed: Connection refused") == "refused"
    assert classify("TLS handshake failed") == "tls"
    assert classify("av_interleaved_write_frame(): Broken pipe") == "broken_pipe"
    assert classify("all fine") is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_live_settings_make_a_valid_file(tmp_path):
    s = StreamSettings()
    out = tmp_path / "t.flv"
    subprocess.run(ffmpeg_args("test", None, s, str(out), progress=str(tmp_path / "p"), seconds=7),
                   check=True, capture_output=True, timeout=120)
    rep = validate_file(str(out), s)
    assert rep["ok"], rep


def test_split_args_capture_and_mux():
    from cuneural.stream import StreamSettings, split_args
    s = StreamSettings()
    cap, mux = split_args("desktop", "CABLE Output (VB-Audio Virtual Cable)", s, "rtmps://h/live2/KEY", 50400, "cap.progress")
    assert "gdigrab" in cap and "dshow" not in cap and cap[-1].startswith("udp://127.0.0.1:50400")
    assert "libx264" in cap and cap[cap.index("-g") + 1] == "60" and "-c:a" not in cap
    assert "gdigrab" not in mux and "dshow" in mux and mux[mux.index("-c:v") + 1] == "copy"
    assert mux[mux.index("-c:a") + 1] == "aac" and mux[mux.index("-ar") + 1] == "48000"
    assert mux[-1] == "rtmps://h/live2/KEY" and mux[mux.index("-f", mux.index("-ac")) + 1] == "flv"


def test_preset_control():
    import pytest
    from cuneural.stream import StreamSettings
    assert StreamSettings().preset == "veryfast"
    assert StreamSettings.from_control({"preset": "superfast"}).preset == "superfast"
    with pytest.raises(ValueError):
        StreamSettings.from_control({"preset": "placebo"})
