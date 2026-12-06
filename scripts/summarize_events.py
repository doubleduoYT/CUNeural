#!/usr/bin/env python3
"""Summarize run_survival.py JSON events (derived numbers only; safe for public logs)."""

import argparse
import collections
import json
from pathlib import Path


def summarize(lines):
    n, acts, comps, episodes, other, last = 0, collections.Counter(), collections.Counter(), [], [], None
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
                episodes.append(ev["episode"])
            last = ev
        elif kind != "checkpoint":
            other.append({k: ev[k] for k in ev if k in ("event", "message", "mode", "algo", "source", "stopped")})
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
    print(json.dumps(s, indent=1)[:4000])


if __name__ == "__main__":
    main()
