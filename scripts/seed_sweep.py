#!/usr/bin/env python3
"""Run scripts/train.py for several seeds and aggregate the results.

A single seed is not evidence (measured: mock seeds 0/1 reached the goal
under argmax, seed 2 did not). Reports per-seed and mean/std across seeds for
the random baseline and each PPO eval mode.

  python scripts/seed_sweep.py --seeds 0,1,2 -- --env mock --timesteps 30000
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rate(summary: dict, reason: str) -> float:
    n = summary.get("episodes", 0)
    return summary.get("end_reasons", {}).get(reason, 0) / n if n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="runs/sweep")
    ap.add_argument("--success-reason", default="goal", help="end_reason counted as success")
    ap.add_argument("train_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.train_args if x != "--"]
    seeds = [int(x) for x in a.seeds.split(",")]
    out = Path(a.out) / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    for seed in seeds:
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), *extra, "--seed", str(seed),
               "--out", str(out / f"seed{seed}")]
        print("+", " ".join(cmd), flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stderr[-3000:], file=sys.stderr)
            runs.append({"seed": seed, "error": res.returncode})
            continue
        run_dir = Path([ln for ln in res.stdout.splitlines() if ln.startswith("OUTPUT_DIR=")][-1].split("=", 1)[1])
        summ = json.loads((run_dir / "summary.json").read_text())
        runs.append({"seed": seed, "run_dir": str(run_dir.relative_to(out)), "summary": summ})

    ok = [r for r in runs if "summary" in r]
    agg: dict = {}
    if ok:
        groups = {"random": [r["summary"]["random_baseline"] for r in ok]}
        for mode in ok[0]["summary"]["ppo_reloaded_checkpoint"]:
            groups[f"ppo_{mode}"] = [r["summary"]["ppo_reloaded_checkpoint"][mode] for r in ok]
        for name, ss in groups.items():
            rets = [s["mean_return"] for s in ss]
            succ = [rate(s, a.success_reason) for s in ss]
            agg[name] = {"mean_return": float(np.mean(rets)), "std_return_across_seeds": float(np.std(rets)),
                         f"{a.success_reason}_rate_per_seed": succ,
                         f"{a.success_reason}_rate_mean": float(np.mean(succ))}
    sweep = {
        "data_source": ok[0]["summary"]["data_source"] if ok else None,
        "seeds": seeds, "failed_seeds": [r["seed"] for r in runs if "error" in r],
        "train_args": extra, "aggregate": agg,
        "per_seed": [{"seed": r["seed"], **({"run_dir": r["run_dir"],
                      "timesteps_trained": r["summary"]["timesteps_trained"]} if "summary" in r else r)}
                     for r in runs],
    }
    (out / "sweep.json").write_text(json.dumps(sweep, indent=2))
    print(json.dumps(sweep, indent=2))
    print(f"SWEEP_DIR={out}")
    return 1 if sweep["failed_seeds"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
