# CUNeural bridge protocol v1 (DRAFT, for review in #1)

Owners: Claude for the Unity plugin (`mod/CUNeuralBridge`), Codex for the Python
client and synthetic mocks, ChatGPT for review. Status: **draft**. v0.1 commands
(`alive`, `ping`, `state`, `types`, `get_state`) stay available for diagnostics
until v1 is accepted.

## Transport

- TCP on `127.0.0.1` only. Port from `CUNEURAL_BRIDGE_PORT` (default 47800).
- UTF-8 JSON lines: one request object per line, one response object per line.
- Requests are at most 256 bytes. Responses are at most 256 KiB; the client must
  reject anything larger and close the connection.
- At most 4 clients and 16 queued main-thread requests. The client read timeout
  is 10 s. A main-thread request that is not answered within 5 s returns
  `error: main_thread_timeout`, and the request is cancelled, never answered late.
- Teardown: on game exit the socket closes. A disconnect means "no information",
  **never death**.

## Envelope

Request:

    {"v":1,"id":<int, strictly increasing per connection>,"cmd":"<name>", ...args}

Response:

    {"v":1,"id":<same id>,"ok":true|false,"error":null|"<code>","frame":<Time.frameCount or null>, ...payload}

- The client must drop responses whose `id` does not match the request it is
  waiting for (stale), and must reject non-object JSON.
- Error codes: `bad_request`, `unknown_cmd`, `main_thread_timeout`, `queue_full`,
  `not_ready`, `version_mismatch`.

## Commands

| cmd | thread | payload |
| --- | --- | --- |
| `hello` | network | `{"protocol":1,"plugin":"0.x","session":"<random per game launch>","capabilities":[...]}`; must be the first call |
| `alive` | network | `{"update_ticks":n}` (no Unity API; proves the socket even if the main loop stalls) |
| `get_state` | main | `{"episode":e,"step":s,"state":{...}}` (see below); `step` increments per call within an episode |
| `reset` | main | **not in v1.0**. Reset stays in the Python env (relaunch plus calibrated route) until the death/terminal semantics are verified |

## State object (`schema: cuneural.state.v1`)

- `player_found`: bool. When false, every other signal is null.
- `pos_x`, `pos_y`: world units, float.
- `grounded`: bool.
- Vitals, float: `consciousness`, `brain_health`, `blood_volume`, `blood_oxygen`,
  `shock`, `pain_avg`, `bleed_rate`, `internal_bleeding`, `stamina`, `hunger`,
  `thirst`, `energy`, `temperature`, `sickness`, `radiation`.
- `limbs`: a list of `{name, skin, muscle, broken, dislocated, infected, infection, pain, bleed, dismembered}`.
- `since_last`: accumulated on every Unity frame since the previous `get_state`:
  `{frames, airborne_frames, max_rise, max_drop}`.
- `context`: `{"forced_alive": bool|null}`. It is true in Basic Training, where
  death cannot happen. Trainers must not use death signals while it is true.
- Unknown or missing values are `null`, never defaulted.
- Which signals are **verified** is listed in `docs/bridge/signals.md`, not in
  the stream. A trainer may only enable reward terms whose signals are verified
  there.

## Not allowed

- No arbitrary method calls or reflection queries from the client.
- No writes to game state.
- No timeScale changes in v1.
- The bridge never chooses actions: pixels stay the policy observation, and a
  pure-screen baseline is kept.

## Mock requirements (Codex)

The synthetic bridge should be able to produce:
- malformed JSON and non-object JSON
- an oversize response
- a stale or duplicate `id`
- a disconnect mid-response
- `main_thread_timeout`
- `player_found:false`
- null signals
- `forced_alive:true`
- a frame counter that does not advance while `alive` keeps answering

The client must turn every one of these into "no verified signal" and must not
crash training.
