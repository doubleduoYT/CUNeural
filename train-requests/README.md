# Real-game training requests

Each committed change to `request.json` starts **one** bounded run of
`.github/workflows/train-game.yml` on a standard Windows runner (free for public
repositories). Fields: `algo` (`maskable` | `recurrent_masked`), `minutes` (1–300),
`resume_run_id` (empty, or the id of an earlier `train-game` run to continue from).
The run uploads model checkpoints (weights only) and summaries as the artifact
`game-model-<run id>`; evaluation footage is encrypted and never published.
