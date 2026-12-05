# Providing the game files (owner only)

The repository is public and must never contain the game. CI fetches an
authorised private copy at run time from a URL stored as an encrypted
**repository secret**, extracts it under `$RUNNER_TEMP` (outside the
checkout), and the runner is destroyed after the job.

## Steps (works from a phone browser)

1. Zip the game folder as you run it: the folder that contains the game
   `.exe` and its `*_Data` folder. Any of zip / 7z / tar.gz works.
2. Upload the zip to Google Drive and create a share link
   (*Anyone with the link → Viewer*). Keep the link private; it only goes
   into the secret below. Revoke the link when no longer needed.
3. Optional but recommended: get the zip's SHA-256. If you skip this, the first
   `real-game` run prints the hash in its log, and you can add it afterwards.
4. On github.com (mobile browser, "Desktop site" if needed):
   *Repository → Settings → Secrets and variables → Actions → New repository secret*
   - `CU_GAME_URL` = the Drive share link (or any direct HTTPS download URL)
   - `CU_GAME_SHA256` = the hash (optional)
5. *Actions → real-game → Run workflow*, `mode = probe`. Leave `game_exe` empty to
   auto-detect the single game `.exe` (UnityCrashHandler and uninstallers are excluded).

Secrets are masked in logs and are not passed to workflows from forks.

## What is uploaded

| Artifact | Contents | When |
|---|---|---|
| `real-<mode>-report-*` | `report.json`, the game process log, metrics CSVs, summary and PPO checkpoints | always |
| `real-<mode>-media-*` | PNG frames and MP4 recordings of actual gameplay | only if `publish_actual_media = true` |

Artifacts of a public repository can be downloaded by any signed-in GitHub
user, so enabling `publish_actual_media` is the owner's decision. Game files
themselves are never uploaded.

## Alternatives

- Private storage with a token: upload the zip as a release asset of a separate
  **private** repository. Store a fine-grained read-only token and use the
  asset API URL. This needs a small workflow change; ask in #1.
- Run the same scripts locally or on a private runner with
  `CU_GAME_DIR=/path/to/game`.
