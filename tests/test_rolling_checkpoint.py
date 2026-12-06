import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from stable_baselines3 import PPO

from cuneural.cli import fingerprint, save_latest, train


def test_failed_rolling_save_preserves_previous_checkpoint(tmp_path):
    metadata = {"backend": "vision", "model": "cnn"}

    class Agent:
        def save(self, path):
            path.write_bytes(b"complete")

    save_latest(Agent(), tmp_path, metadata)

    class InterruptedAgent:
        def save(self, path):
            path.write_bytes(b"partial")
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        save_latest(InterruptedAgent(), tmp_path, metadata)

    assert (tmp_path / "latest.zip").read_bytes() == b"complete"


def test_resuming_ppo_applies_overrides_to_restored_optimizer(tmp_path):
    base = Path("configs")
    config = json.loads((base / "mock.json").read_text())
    metadata = {"backend": "mock", "stage": 1, "model": "mlp", "profile_sha256": fingerprint(config, base)}
    args = SimpleNamespace(
        model="mlp", ppo_overrides=None, rolling=True, checkpoint=None, device="cpu",
        out=tmp_path, seconds=0, steps=128, save_every=1024,
    )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        train(args, config, base, metadata)
        args.checkpoint = tmp_path / "latest.zip"
        args.ppo_overrides = base / "ppo-conservative.json"
        train(args, config, base, metadata)
    finally:
        torch.set_num_threads(threads)

    policy = PPO.load(args.checkpoint, device="cpu")
    assert (policy.num_timesteps, policy.target_kl) == (256, 0.015)
    assert policy.learning_rate == 0.0001
    assert {group["lr"] for group in policy.policy.optimizer.param_groups} == {0.0001}
    assert json.loads(args.checkpoint.with_suffix(".json").read_text()) == metadata
