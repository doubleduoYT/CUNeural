import json

from scripts.report import replay_table


def test_report_distinguishes_observed_overlay_from_missing_detector(tmp_path):
    for index in (1, 2):
        folder = tmp_path / f"eval-{index}"
        folder.mkdir()
        (folder / "evaluation.json").write_text(json.dumps({"episodes": [{
            "right_input_fraction": 0.25, "longest_right_streak": 1, "camera_cells": 4,
        }]}))
        action = {
            "detected": {"red_overlay": True} if index == 1 else None,
            "reward_components": {"progress": 0},
        }
        (folder / "replay_actions.jsonl").write_text(json.dumps(action) + "\n")

    table = replay_table(tmp_path)
    assert "<td>eval-1</td><td>1</td><td>25.0%</td><td>1</td><td>4</td><td>1</td><td>0.000</td>" in table
    assert "<td>eval-2</td><td>1</td><td>25.0%</td><td>1</td><td>4</td><td>—</td><td>—</td>" in table
