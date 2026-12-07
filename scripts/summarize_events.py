#!/usr/bin/env python3
"""Summarize run_survival.py JSON events (derived numbers only; safe for public logs)."""

import argparse
import collections
import json
from pathlib import Path


def summarize(lines):
    n, acts, comps, episodes, other, last = 0, collections.Counter(), collections.Counter(), [], [], None
    launch, fresh = 0, False   # each "start" is a new game process, i.e. a fresh expedition
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind = ev.get("event")
        if kind == "step":
            n += 1
            acts[ev.get("action")] += 1
            for k, v in (ev.get("components") or {}).items():
                comps[k] += v
            if ev.get("episode"):
                episodes.append(dict(ev["episode"], launch=launch, fresh=fresh))
                fresh = False
            last = ev
        elif kind != "checkpoint":
            if kind == "start":
                launch, fresh = launch + 1, True
            other.append({k: ev[k] for k in ev if k in ("event", "message", "mode", "algo", "source", "stopped", "reason", "steps")})
    return {"step_events": n, "last_step": last.get("steps") if last else None,
            "wall_seconds": last.get("wall") if last else None,
            "top_actions": acts.most_common(8), "component_sums_sampled": {k: round(v, 3) for k, v in comps.items()},
            "episodes": episodes, "last_stats": last.get("stats") if last else None, "events": other}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = Path(a.events)
    s = summarize(p.read_text(errors="replace").splitlines() if p.exists() else [])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, indent=2))
    print(json.dumps({k: v for k, v in s.items() if k != "episodes"}, indent=1)[:4000])
    # one compact line per episode, so long runs are not cut off in the public log
    keys = ("cells", "mined", "mined_unpaid", "max_dist", "max_up", "max_down", "stall_steps")
    print("episode launch fresh " + " ".join(keys))
    for i, e in enumerate(s["episodes"]):
        print(f"ep {i} {e['launch']} {int(e['fresh'])} " + " ".join(str(e.get(k, "-")) for k in keys))


if __name__ == "__main__":
    main()
