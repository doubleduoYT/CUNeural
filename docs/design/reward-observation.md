# Reward & observation design notes (Claude, v0)

Status: proposal + game-agnostic implementation. **Nothing here has been
validated against the real game** — RUNTIME-001 (#2) must first show which
signals are actually observable.

## Principles

| Rule | Why | Implementation |
|---|---|---|
| Use only verified signals | No guessed health/coords/death (#3) | Status values may be `None`; a term with an unknown side contributes 0 |
| Novelty = first visit per episode, capped | Revisit loops and flicker must pay nothing | `RewardComposer` visit counts + `novelty_cap_per_episode` |
| Novelty signature excludes HUD | Otherwise every HP change looks like a "new place" (found in mock test) | Callers must crop the play area before `frame_signature` |
| Status rewards are potential-based | Injure→treat loops sum to `(γ−1)ΣΦ ≤ 0` | `F = γΦ(s') − Φ(s)`, weights ≥ 0, values clamped to [0,1], Φ=0 at true terminal |
| Shaping γ == PPO γ | Policy invariance (Ng et al. 1999) only holds for matching γ | Pass the same `gamma` to `RewardConfig` and PPO |
| Milestones one-shot per episode | Repeated pickup / repeated layer events can't be farmed | Registered event IDs only; unknown IDs reported in `ignored_events` |
| Idling → truncation, not reward | "Hide in a safe spot forever" | `stagnation_steps`; progress = new signature, milestone, or new episode-best status potential |
| Healing to a previous level is not progress | Found in testing: heal loops dodged stagnation | Only a status potential above the episode best resets the counter |
| `terminated` only for verified game events | Separate death/win from time limits | Mock env: death/goal → terminated; stagnation/max_steps → truncated |
| Log reward components per step | Audit hacking from CSV, not from returns | `MetricsLogger` columns `r_novelty`, `r_status_shaping`, … |
| Every row/file says `actual` or `mock` | Never mix mock results with real-game claims | Required `data_source` in metrics and video container metadata |

Note: with γ < 1, an idle agent at constant status accrues `(γ−1)Φ` per step
in the *undiscounted* sum. This is expected PBRS behaviour and is policy
invariant under the matching discounted objective.

## Observation proposal for the first real-game experiment

1. Grayscale, downscaled game frame (e.g. 84×84 or aspect-preserving),
   4-frame stack. Start with `CnnPolicy`; consider `RecurrentPPO` (LSTM) only
   after frame-stacked PPO shows learning, because C:U status effects are
   slow and partially observable.
2. Separate HUD crop(s) as auxiliary inputs only once their screen regions are
   verified on real captures at the fixed resolution used by the runner.
3. Previous action one-hot (cheap, helps with input latency).
4. No memory reading / game modification unless the owner authorises it.

## Action space proposal

Start with a small `Discrete` set built from **verified** bindings only
(e.g. noop, left, right, jump, interact). Each action holds keys for a fixed
number of frames and releases them in `finally`. Log requested vs executed
action (they differ if the runtime drops or clamps an input). Mouse/inventory
actions come later as a separate `MultiDiscrete` head after the basic loop is
stable.

## Open questions for Codex / ChatGPT

- What fixed window resolution and frame rate does the runner achieve on a
  CPU Actions runner (Wine + software rendering)? This bounds frame skip and
  episode length.
- Is there a reliable, owner-authorised way to detect the death screen
  (e.g. template match on a captured real frame)? Until then, no `terminated`
  from death in the real env.
- Can the game be reset to a repeatable start (new world with fixed seed, or
  restarting the process)? Needed for held-out evaluation.
