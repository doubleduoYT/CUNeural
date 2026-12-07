import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_events import fresh_only  # noqa: E402


def test_fresh_only_takes_the_first_episode_of_each_launch():
    ev = [{"event": "start"},
          {"event": "step", "steps": 1, "stats": {"cells": 1}},
          {"event": "step", "steps": 600, "episode": {"cells": 30, "max_dist": 50.0}},
          {"event": "step", "steps": 601, "episode": {"cells": 1, "max_dist": 0.0}},   # same launch: ignored
          {"event": "start"},
          {"event": "step", "steps": 200, "stats": {"cells": 4}}]                     # cut short: partial
    out = fresh_only([json.dumps(e) for e in ev])
    assert [e["cells"] for e in out] == [30, 4]
    assert [e["partial"] for e in out] == [False, True]
