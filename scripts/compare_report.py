#!/usr/bin/env python3
"""Merge train_survival.py report.json files and rank arms across seeds (mock data only).

Per arm and seed: steps at which each curriculum level was cleared (promotion), the final
level, and the last stochastic evaluation at that level. Arms are ranked by mean levels
cleared, then by mean steps to clear level 1 (an arm that never clears it counts as the
full budget + 1).
"""

import argparse
import collections
import json
import statistics
from pathlib import Path

GATE = {"left_start": 0.7, "passed_mined": 1.0}   # same gate as scripts/train_survival.py


def arm_rows(report):
    budget = report["train_steps"]
    for key, res in report["results"].items():
        arm, seed = key.split("/")
        evals = res.get("evals") or []
        cleared = {}
        for e in evals:   # a level counts as cleared at the first trained evaluation that passes the gate
            m = e.get("mean") or {}
            if e.get("steps") and e.get("level") is not None and all(m.get(k, 0) >= v for k, v in GATE.items()):
                cleared.setdefault(e["level"], e["steps"])
        final = evals[-1] if evals else {}
        fal = res.get("final_all_levels") or {}
        solved = sorted(int(l) for l, m in fal.items() if all(m.get(k, 0) >= v for k, v in GATE.items()))
        yield arm, seed, {"budget": budget, "cleared": cleared, "final_all_levels": fal, "final_levels_solved": solved,
                          "final_left_start_mean": (sum(m.get("left_start", 0) for m in fal.values()) / len(fal)) if fal else None, "final_level": res.get("level"),
                          "final_eval": final.get("mean", {}), "final_eval_level": final.get("level"),
                          "steps_done": res.get("steps", 0), "finished": bool(res.get("done"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    by_arm = collections.defaultdict(dict)
    budget = None
    for p in a.reports:
        r = json.loads(Path(p).read_text())
        budget = r["train_steps"]
        for arm, seed, row in arm_rows(r):
            by_arm[arm][seed] = row
    table = []
    for arm, seeds in by_arm.items():
        l1 = [s["cleared"].get(1, budget + 1) for s in seeds.values()]
        levels = [len(s["cleared"]) for s in seeds.values()]
        fin = [s["final_left_start_mean"] for s in seeds.values() if s["final_left_start_mean"] is not None]
        table.append({"arm": arm, "seeds": len(seeds), "levels_cleared_mean": statistics.mean(levels),
                      "final_solved_mean": statistics.mean(len(s["final_levels_solved"]) for s in seeds.values()),
                      "final_left_start_mean": statistics.mean(fin) if fin else None,
                      "level1_cleared_by_seeds": sum(x <= budget for x in l1),
                      "steps_to_level1_mean": statistics.mean(l1),
                      "steps_done_mean": statistics.mean(s["steps_done"] for s in seeds.values()),
                      "all_finished": all(s["finished"] for s in seeds.values()), "per_seed": seeds})
    # Progression first (levels cleared during training, available for every arm, finished or
    # time-boxed), then retention on all levels (only meaningful when every seed finished).
    table.sort(key=lambda t: (-t["levels_cleared_mean"], -t["final_solved_mean"], -(t["final_left_start_mean"] or 0),
                              t["steps_to_level1_mean"]))
    out = {"data_source": "mock", "budget_steps": budget, "ranking": table}
    for t in table:
        print(f"{t['arm']:18s} seeds={t['seeds']} levels_cleared={t['levels_cleared_mean']:.2f} "
              f"L1_cleared={t['level1_cleared_by_seeds']}/{t['seeds']} steps_to_L1={t['steps_to_level1_mean']:.0f} "
              f"final_solved={t['final_solved_mean']:.2f} final_left_start={t['final_left_start_mean']} "
              f"steps_done={t['steps_done_mean']:.0f} all_finished={t['all_finished']}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
