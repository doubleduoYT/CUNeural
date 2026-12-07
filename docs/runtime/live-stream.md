# Live stream (YouTube) — supervised, separate from play and training

## Processes

| process | started by | depends on |
| --- | --- | --- |
| game (research copy) | `scripts/run_survival.py` (one per life, relaunched on death / lost player / trapped expedition) | nothing in the stream |
| training (PPO updates during play, checkpoints every 5 min) | the same `run_survival.py` process | nothing in the stream |
| **stream supervisor** | the play job, in the background (`scripts/stream_supervisor.py`) | only its own ffmpeg |
| ffmpeg (one connection) | the supervisor, stopped by PID with its children | the screen and the virtual audio device |
| with game sound (split mode): capture ffmpeg + mux ffmpeg | the supervisor, started and stopped as one unit | capture: the screen only, encoded H.264 to local UDP; mux: copies that video, adds the sound, pushes RTMPS |

The supervisor never stops the game or training, and they never wait for it. A stream fault restarts
only ffmpeg.

## Why split mode

With a live sound input in the same ffmpeg as the screen grab, 52–78 % of video frames were duplicates (attempt 5 preflight; stream-test 47877106133). Neither wallclock timestamps (57 %), a smaller buffer (41 %), nor reading the sound in another process (43 %) fixed it. Capturing and encoding the screen in its own process did: 0 % (47878094297). The supervisor with split mode and the real virtual cable ran 52 s at 0.3 % duplicates, and its output passed all 9 ingest checks (47879783463, local RTMP sink).

## Updating the stream code without restarting play

Raise `supervisor_rev` in `train-requests/stream-control.json`. The supervisor stops its ffmpeg, fetches only `scripts/stream_supervisor.py` and `cuneural/stream.py` from the branch, checks that they compile, and restarts itself with the same arguments. If anything fails it keeps the current code. The game and training are not touched. The play job runs the supervisor in a keeper loop: after an update the supervisor exits with code 75 and the loop starts the new code at once (after a crash, 10 s later). Verified on Windows (stream-test 47889017928): exit 75, restart, connected again. **Incident:** the first version re-executed itself with `os.execv`. On Windows that does not quote arguments with spaces (the audio device name), the restarted supervisor never came back, and the stream of play 47881117216 stopped at 18:07 UTC. The play had to be restarted (attempt 9). The Linux mock test could not show this.

## Watchdog and reconnection

Each check runs every second on ffmpeg's `-progress` report:

| fault | trigger |
| --- | --- |
| `exit` / `connect_<kind>` | ffmpeg exited. Before the first data, stderr classifies it as `refused`, `tls`, `dns`, `io` or `broken_pipe`. |
| `startup` | no progress report within 25 s |
| `frame_stall` | no new frame, or no report at all, for 15 s |
| `data_stall` | no new bytes sent for 15 s |
| `slow` | speed below 0.8× for 15 s |
| `dup_flood` | more than 50 % of new frames are duplicates, which means the screen capture is starved. After two of these with game sound, the supervisor falls back to a silent track **for 10 minutes**, then tries game sound again (the wait doubles after each new fallback, up to 1 hour). Mock-tested with a fake ffmpeg: fallback → restore → fallback with 2× wait. Before this fix the fallback was permanent, which is a likely cause of sound only at the start of attempt 5 (not confirmed: the job log is unreadable while it runs). |

Backoff is `min(120, 2 × 2^n)` s plus up to 20 % jitter. `n` resets after 60 s of healthy streaming. Control changes reconnect immediately.

Ingest: `rtmps://a.rtmps.youtube.com:443/live2/<key>`. The key comes from secret `YT_STREAM_KEY`. It only lives in the
environment, and every line the supervisor prints or writes has it replaced by `<redacted>`.

## Encoding (YouTube ingest settings)

One builder, `cuneural/stream.py: ffmpeg_args`, serves both the live push and the validation files:

- Video: H.264 **High** (x264 preset `veryfast`, as OBS uses for YouTube), yuv420p, 1280×720, 30 fps CFR, 2500 kbps CBR (`nal-hrd=cbr`, maxrate = bitrate, buffer 2×).
  - Correction: until this change the docs said High, but the stream was **Constrained Baseline**. `-preset ultrafast` turns off CABAC and the 8×8 transform, and `-profile:v high` does not change that. validate_file only checked "H.264", so it missed it. Found by an ingest analysis of the received FLV (stream-test 47885037502) while YouTube showed a good connection but no picture. `validate_file` now also checks the profile.
- Key frames: GOP 60 = 2 s (`keyint_min 60`, `sc_threshold 0`, forced key frames every 2 s).
- Audio: AAC-LC, 48 kHz, stereo, 128 kbps.

`validate_file` checks all of these with ffprobe plus a full decode. `scripts/flv_ingest_check.py` checks what a strict ingest sees at the start of a received stream: a key frame first, the A/V start gap, interleaving, and timestamp gaps. Both modes pass (split: audio leads video by 0.6 s, interleave gap 0.03 s).

## Owner control without restarting anything: `train-requests/stream-control.json`

The running job reads this file from the branch every 60 s:

```json
{"reconnect": 0, "enabled": true, "audio": "game", "width": 1280, "height": 720, "fps": 30, "video_kbps": 2500}
```

- **reconnect**: raise the number to force a fresh connection. Use it when YouTube Studio is stuck on "preparing".
- **enabled**: `false` stops streaming; `true` resumes it.
- **audio**: `game` or `silent`.
- **width/height**: 1280×720, 854×480, 1920×1080 or 640×360.
- **fps**: 24, 25, 30 or 60.
- **video_kbps**: 500–9000.
- **preset**: veryfast (default), superfast or ultrafast. Lower it if the watchdog reports `slow`. ultrafast gives Constrained Baseline.
- **supervisor_rev**: raise it to load new stream code (see above).

Invalid values are rejected and the stream keeps its current settings.

## Status while the job runs

Every 5 minutes the job posts a commit status `live-stream` on the run's commit, for example
`connected frame=… dup=0.02 audio=game launches=1 faults=0`. It is readable through the API while the job
runs; job logs are not. If secrets `YT_OAUTH_CLIENT_ID`, `YT_OAUTH_CLIENT_SECRET` and
`YT_OAUTH_REFRESH_TOKEN` (scope `youtube.readonly`) exist, `scripts/youtube_status.py` also prints
YouTube's own view:

- the stream's status and health, and whether it is ours (matched by a key hash);
- the broadcast's life cycle and its auto-start / auto-stop flags.

Without those secrets it prints "not configured". This part is **not verified**, since no OAuth credentials exist yet.

## Verification

| what | data | result |
| --- | --- | --- |
| Encoding settings, synthetic inputs | **mock** (this container, ffmpeg 6.1) | all 9 checks pass: H.264, yuv420p, 1280×720, 30.0 fps, key frames every 2.0 s, AAC-LC, 48 kHz, stereo, full decode clean |
| Encoding settings, real runner inputs (desktop + virtual-cable audio) | **actual** (stream-regression 47834721351, Windows) | all 9 checks pass for the default settings and for a control-changed set (854×480, 1500 kbps, silent) |
| Fault regression, mock training + local RTMP sink | **mock** | 4/4 cases recover: ffmpeg killed; sink down 20 s (backoff 1.2 → 1.0 → 2.1 → 4.4 → 8.8 s); ffmpeg frozen → `frame_stall`; control change applied (silent, 1500 kbps). In each window the training kept its process and gained 2.9–3.2k steps and 7–8 checkpoints |
| Fault regression, **real game** training + real desktop/audio capture + Windows ffmpeg → local RTMP sink | **actual** (47834721351) | 4/4 cases recover (backoff 1.1 → 1.1 → 2.3 → 4.5 s). The game and training processes are unchanged, and real-game training gained 40–80 steps in each 90 s window. Checkpoints: the job keeps only the newest 3, so the count cannot show progress; the regression now also checks that the newest checkpoint was rewritten during each window (added after this run) |
| Live push to YouTube via RTMPS with the supervisor | actual (play 47835037575) | running; result per the owner's Studio view and the `live-stream` status |
| Game sound + screen capture together over hours | actual (attempt 4 log) | **problem found**: 78 % duplicated frames with the old setup. Fixed with a smaller dshow buffer, the `dup_flood` watchdog and the silent fallback; the long-run share after the fix is still to be measured |
| YouTube API status | — | not verified (needs OAuth secrets) |
| Attempt 6 outage (owner report "live not on") | actual | ffmpeg 9.1 on the runner refuses `-thread_queue_size` as an input option, so every launch exited (reproduced in stream-test 47872770445 with the play job's exact arguments). Fixed; the same supervisor then connected to YouTube RTMPS for 88 s without faults (47873805176). The local ffmpeg 6.1 accepted the option, so mock tests could not catch it; the preflight now raises an error annotation when it fails |
| Real-game fault regression with split mode and game sound | actual (47882955755) | 4/4 cases recover; the game and training processes are unchanged; real-game training gained 36–60 steps in each 90 s window; the newest checkpoint was rewritten in every window |
| YouTube "good connection, no picture" (attempts 3–8) | actual analysis, cause **not confirmed** | Our side streams without faults. The only deviation found from YouTube's recommended settings was the Constrained Baseline profile, now High via `veryfast` (attempt 9 onwards, 18:31 UTC; the in-place update failed, see the incident above). Whether YouTube then shows the picture is for the owner to see |
| Death relaunch | actual (play attempt 6) | 1 life ended with reason `dead` from the new bridge field and the game was relaunched |
