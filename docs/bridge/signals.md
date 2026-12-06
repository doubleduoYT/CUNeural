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
| `player_screen`, `cursor_screen`, `cursor_world` | **cursor-to-world mapping verified** (2 runs) | 47605990345, 47606527267: moving the cursor 120 px right/left and 90 px down/up moved `cursor_world` by +16.5 / −16 / −11.25 / +7.75 world units (≈7.75 px per unit at 1024×768), and the game's own body look target equalled `cursor_world` exactly. **The camera follows the cursor**, so a fixed pixel offset does not hit a fixed world point: aiming must be closed-loop (re-read the state) or relative to `player_screen` read in the same step |
| `terrain.player_block`, `terrain.near`, `terrain.cursor_block`, `terrain.cursor_solid` | block lookup works (1 run) | 47606923882: the game's own block lookup returns a 9×9 occupancy grid around the player; 1 world unit = 1 block; the player body spans about 3 blocks (floor at dy = −3) |
| mining control (left button held on an aimed adjacent block) | **verified** (1 run, 3/3 trials) | 47607608907: with the cursor held on a solid block 2–3 blocks from the player centre (closed-loop aim), a 6 s left-button hold removed the block every time (`near` occupancy before/after), with 10–32 block-damage calls and 1–3 block-set calls; mining the block under the feet dropped the player 1 block, and an item appeared in the inventory bar. Right button: no block change |
| `since_last.block_damage_calls`, `since_last.block_set_calls`, `terrain.*_calls_total` | counters work | idle and UI-key trials: 0 calls; mining trials: non-zero. World generation makes thousands of set calls at load, so only deltas count |
| `since_last.blocks_removed`, `terrain.removed_total` (set calls with block id 0) | **verified** (1 run, 3/3 trials) | 47608046608: `removed` = 1 in both trials where the occupancy grid lost the target block and 0 in the trial where the block stayed solid (6 damage calls, not enough). Used as the game's `terrain_removed` reward signal, capped per episode |
| UI keys `r`, `c`, `tab` | **visual effect observed, toggle state not reproducible yet** | `r` showed a health/body panel in both runs (47605990345 after the first press; 47606527267 only after the second press) and `c` a crafting list (47605990345); `esc` did not close them. `tab` changed the screen slightly. `e`, `f`, `q` showed no visible change with nothing nearby. The open/closed state must be read (bridge or screen) before these keys can be enabled for the policy |
| open-floor jump (expedition) | **verified** (1 run, 3 of 3 holds ≥0.4 s) | 47611090395: holding `space` 0.4 s or 1.0 s, alone or with `d`, gave 3–4 airborne frames and a rise of 5.1–5.3 blocks; a 0.1 s tap gave none. In the training room jumping never worked, apparently tutorial-gated. Wall climbing (repeated jump while pushing into a wall) raised the player 2–3 blocks per try in one run; not yet reproduced |
| fall injury: `max_drop` with `consciousness`, `shock`, `pain_avg`, `blood_volume` | **verified** for `consciousness` (1 run, 3 falls) | 47611090395: an 11-block drop took consciousness from 100 to 1.4 (shock 31, pain 25); after a further 21-block drop blood volume was 64 and the body was not standing, so walking and mining did nothing. Large drops are the main real cause of "getting stuck". The game reward uses `fall` (drop ≥ 8 blocks) and consciousness loss; recovery is not rewarded |
| death / terminal | **unknown; cannot be observed in Basic Training** | The training-room tutorial object has a force-player-alive flag set (47601820316), so the player cannot die there. Death must be verified in a normal run. Training-room episodes should end by time or goal, never by death |

Raw values are only ever stored in the encrypted private channel
(`docs/runtime/private-diagnostics.md`). Public reports carry derived numbers
only, such as position deltas and null-signal lists.
