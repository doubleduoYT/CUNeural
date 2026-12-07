#!/usr/bin/env python3
"""Record the default playback device through WASAPI loopback and print its level (runner check).

Used to verify that game audio can be captured on a headless Windows runner with a virtual
audio device (windows/setup_virtual_audio.ps1). Prints only levels, never audio.
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--label", default="tone")
    a = ap.parse_args()
    import soundcard as sc
    spk = sc.default_speaker()
    mic = sc.get_microphone(id=str(spk.name), include_loopback=True)
    with mic.recorder(samplerate=48000, channels=2) as r:
        x = r.record(numframes=int(48000 * a.seconds))
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    db = 20 * np.log10(max(rms, 1e-9))
    print(f"loopback {a.label}: device={spk.name!r} frames={len(x)} rms_dbfs={db:.1f} peak={float(np.abs(x).max()) if x.size else 0:.3f}")


if __name__ == "__main__":
    main()
