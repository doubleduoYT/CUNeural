import json
import subprocess
import sys
from pathlib import Path


def test_trapped_expedition_checkpoints_and_asks_for_restart(tmp_path):
    # 1-step mock episodes never leave the first cell: two in a row count as trapped
    cfg = json.loads(Path("configs/mock-survival.json").read_text())
    cfg.update(episode_steps=1, trapped_restart_episodes=2)
    c = tmp_path / "trap.json"
    c.write_text(json.dumps(cfg))
    r = subprocess.run([sys.executable, "scripts/run_survival.py", "--config", str(c), "--algo", "maskable",
                        "--steps", "4000", "--device", "cpu", "--run-dir", str(tmp_path / "run")],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    events = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    kinds = [e["event"] for e in events]
    assert r.returncode == 3 and "restart" in kinds and "done" not in kinds, r.stdout[-500:]
    assert list((tmp_path / "run" / "checkpoints").glob("maskable_*.zip"))
