"""Build a standalone HTML dashboard from sampled run metrics."""
import html
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(folder):
    rows = [json.loads(line) for line in (folder / "training.jsonl").read_text().splitlines()]
    if not rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    for axis, (key, title) in zip(axes.flat, [
        ("steps_per_second", "Training steps/s"), ("mean_return", "Mean episode return"),
        ("mean_survival_steps", "Mean survival steps"), ("goal_rate", "Goal rate"),
        ("cpu_percent", "Process CPU %"), ("ram_mib", "Process RAM (MiB)"),
    ]):
        values = [(row["steps"], row[key]) for row in rows if row.get(key) is not None]
        if values:
            axis.plot(*zip(*values), marker=".", color="#135f75")
        axis.set(title=title, xlabel="Training steps")
        axis.grid(alpha=0.2)
    graph = io.StringIO()
    fig.savefig(graph, format="svg")
    tables = []
    for name in ("training_summary", "evaluation"):
        path = folder / f"{name}.json"
        if path.exists():
            data = json.loads(path.read_text())
            data.pop("episodes", None)
            tables.append(f"<h2>{name.replace('_', ' ').title()}</h2><pre>{html.escape(json.dumps(data, indent=2))}</pre>")
    svg = graph.getvalue()
    (folder / "report.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>CUNeural report</title>'
        '<style>body{font:16px system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem}'
        'svg{width:100%;height:auto}pre{overflow:auto;background:#eef5f6;padding:1rem}</style>'
        '<h1>CUNeural performance</h1>' + svg[svg.index("<svg"):] + "".join(tables),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
