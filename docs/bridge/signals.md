# Bridge signals (`get_state`, schema `cuneural.state.v1-draft`)

The bridge reports only the allowlisted signals below, under our own names. A
signal can feed reward, reset or termination only once a recorded test on the
real game shows it behaves as expected. Until then the trainer must treat it as
unverified and leave its reward disabled. Missing values are `null`, never
guessed. Pixels remain the policy observation.

| Signal | Status | Evidence |
| --- | --- | --- |
| `pos_x` | direction verified (3 runs) | Windows 47599071220, 47599481663, 47599814022: `d` hold +19 (stops at a wall), `a` hold −25 to −33 |
| `pos_y`, `grounded`, `since_last` | **airborne detection verified** (1 run) | 47601820316: holding `d+space` against the right wall lifted `pos_y` by 4.7 with 4 airborne frames and `grounded=false`, then the player landed. On open floor, a `space` tap, `d+space` tap, or a 1.5 s hold gave no jump, although Unity's legacy Input saw the key (47601510047). The jump condition on open floor is unknown |
| `hunger`, `thirst`, `energy` | trend observed | decreasing over about 10 s; rate and units unverified |
| `consciousness`, `brain_health`, `blood_volume`, `blood_oxygen`, `shock`, `pain_avg`, `bleed_rate`, `internal_bleeding`, `stamina`, `temperature`, `sickness`, `radiation` | present, healthy values only | needs a controlled injury test |
| per-limb `skin`, `muscle`, `broken`, `dislocated`, `infected`, `infection`, `pain`, `bleed`, `dismembered` | present, healthy values only | needs a controlled injury test |
| death / terminal | **unknown; cannot be observed in Basic Training** | The training-room tutorial object has a force-player-alive flag set (47601820316), so the player cannot die there. Death must be verified in a normal run. Training-room episodes should end by time or goal, never by death |

Raw values are only ever stored in the encrypted private channel
(`docs/runtime/private-diagnostics.md`). Public reports carry derived numbers
only, such as position deltas and null-signal lists.
