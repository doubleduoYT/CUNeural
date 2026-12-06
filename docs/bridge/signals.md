# Bridge signals (`get_state`, schema `cuneural.state.v1-draft`)

The bridge reports only the allowlisted signals below, under our own names. A
signal can feed reward, reset or termination only once a recorded test on the
real game shows it behaves as expected. Until then the trainer must treat it as
unverified and leave its reward disabled. Missing values are `null`, never
guessed. Pixels remain the policy observation.

| Signal | Status | Evidence |
| --- | --- | --- |
| `pos_x` | direction verified (3 runs) | Windows 47599071220, 47599481663, 47599814022: `d` hold +19 (stops at a wall), `a` hold −25 to −33 |
| `pos_y`, `grounded`, `since_last` | readable, jump **not observed** | 47599814022: `space` tap, `d+space` and a 1.5 s `space` hold gave 0 airborne frames and no rise over 13 accumulated frames each, in the training room right after Start. Either jump is gated there or it needs something else; do not reward jumping yet |
| `hunger`, `thirst`, `energy` | trend observed | decreasing over about 10 s; rate and units unverified |
| `consciousness`, `brain_health`, `blood_volume`, `blood_oxygen`, `shock`, `pain_avg`, `bleed_rate`, `internal_bleeding`, `stamina`, `temperature`, `sickness`, `radiation` | present, healthy values only | needs a controlled injury test |
| per-limb `skin`, `muscle`, `broken`, `dislocated`, `infected`, `infection`, `pain`, `bleed`, `dismembered` | present, healthy values only | needs a controlled injury test |
| death / terminal | **unknown** | no explicit flag; must be observed (controlled death test) before use |

Raw values are only ever stored in the encrypted private channel
(`docs/runtime/private-diagnostics.md`). Public reports carry derived numbers
only, such as position deltas and null-signal lists.
