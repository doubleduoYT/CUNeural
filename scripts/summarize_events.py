#!/usr/bin/env python3
"""Summarize run_survival.py JSON events (derived numbers only; safe for public logs)."""

import argparse
import collections
import json
from pathlib import Path


def fresh_only(lines):
    """First episode of every game launch (a fresh expedition, starting in the pod). A launch
    that ended before its episode did contributes its last running stats, marked partial."""
    per, cur = [], None
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") == "start":
            cur = {"episode": None, "last": None, "steps": 0}
            per.append(cur)
        elif ev.get("event") == "step" and cur is not None and cur["episode"] is None:
            cur["steps"] = ev.get("steps", 0)
            if ev.get("episode"):
                cur["episode"] = ev["episode"]
            elif ev.get("stats"):
                cur["last"] = ev["stats"]
    out = []
    for c in per:
        e = c["episode"] or c["last"]
        if e is not None:
            out.append(dict(e, partial=c["episode"] is None, steps=c["steps"]))
    return out


def lives(lines):
    """Long play: one record per life (game launch), from its life_end event."""
    out = []
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") == "life_end":
            out.append({k: ev.get(k) for k in ("reason", "steps", "episodes", "cells", "mined", "max_dist", "max_down")})
        elif ev.get("event") == "error":
            out.append({"reason": "error", "steps": None})
    return out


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
    ap.add_argument("--lives", action="store_true", help="long play: one line per life")
    ap.add_argument("--fresh-only", action="store_true", help="first episode of each game launch only")
    a = ap.parse_args()
    p = Path(a.events)
    lines = p.read_text(errors="replace").splitlines() if p.exists() else []
    if a.lives:
        ls = lives(lines)
        reasons = collections.Counter(x["reason"] for x in ls)
        s = {"lives": len(ls), "reasons": dict(reasons), "total_steps": sum(x["steps"] or 0 for x in ls), "per_life": ls}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(s, indent=2))
        print("lives", len(ls), "reasons", dict(reasons), "total_steps", s["total_steps"])
        print("life reason steps episodes cells mined max_dist max_down")
        for i, x in enumerate(ls):
            print("life", i + 1, *[x.get(k) for k in ("reason", "steps", "episodes", "cells", "mined", "max_dist", "max_down")])
        return
    if a.fresh_only:
        eps = fresh_only(lines)
        keys = ("cells", "mined", "mined_unpaid", "max_dist", "max_up", "max_down", "stall_steps")
        agg = {k: round(sum(float(e.get(k) or 0) for e in eps) / max(len(eps), 1), 2) for k in keys}
        s = {"launches": len(eps), "mean": agg, "episodes": eps}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(s, indent=2))
        print("fresh launches", len(eps), "mean", json.dumps(agg))
        print("fresh steps partial " + " ".join(keys))
        for e in eps:
            print(f"fresh {e['steps']} {int(e['partial'])} " + " ".join(str(e.get(k, "-")) for k in keys))
        return
    s = summarize(lines)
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
