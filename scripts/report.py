"""Build a standalone HTML dashboard from sampled run metrics."""
import html
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def replay_table(folder):
    rows = []
    for recording in (folder, *sorted(folder.glob("eval-*"))):
        evaluation = recording / "evaluation.json"
        action_log = recording / "replay_actions.jsonl"
        if not evaluation.is_file() or not action_log.is_file():
            continue
        episodes = json.loads(evaluation.read_text(encoding="utf-8"))["episodes"]
        actions = [json.loads(line) for line in action_log.read_text(encoding="utf-8").splitlines()]
        # Current Windows recordings have one expedition per video.
        if len(episodes) != 1:
            continue
        episode = episodes[0]
        detected = [row.get("detected") or {} for row in actions]
        red = [row for row, state in zip(actions, detected) if state.get("red_overlay")]
        guard_logged = any("red_overlay" in state for state in detected)
        right = episode.get("right_input_fraction")
        cells = (
            recording.name, len(actions), f"{100 * right:.1f}%" if right is not None else "—",
            episode.get("longest_right_streak"), episode.get("camera_cells"),
            len(red) if guard_logged else None,
            f'{sum(row["reward_components"]["progress"] for row in red):.3f}' if guard_logged else None,
        )
        rows.append("<tr>" + "".join(
            f"<td>{html.escape(str(value)) if value is not None else '—'}</td>" for value in cells
        ) + "</tr>")
    if not rows:
        return ""
    headings = ("Recording", "Actions", "Right or jump right", "Longest right streak",
                "Camera cells", "Red overlay steps", "Progress reward during overlay")
    header = "".join(f'<th scope="col">{heading}</th>' for heading in headings)
    return "<h2>Expedition recordings</h2><table><thead><tr>" + header + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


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
        'svg{width:100%;height:auto}pre{overflow:auto;background:#eef5f6;padding:1rem}'
        'table{border-collapse:collapse}th,td{padding:.4rem .7rem;border-bottom:1px solid #dce4e8;text-align:left}</style>'
        '<h1>CUNeural performance</h1>' + svg[svg.index("<svg"):] + replay_table(folder) + "".join(tables),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
