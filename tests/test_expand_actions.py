import gymnasium as gym
import numpy as np
import torch

from cuneural.expand import expand_rows, resume


class Tiny(gym.Env):
    def __init__(self, nvec):
        self.observation_space = gym.spaces.Box(-1, 1, (4,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete(nvec)

    def reset(self, seed=None, options=None):
        return np.zeros(4, np.float32), {}

    def step(self, a):
        return np.zeros(4, np.float32), 0.0, False, False, {}


def test_expand_rows_appends_per_head():
    w = torch.arange(5, dtype=torch.float32)          # heads [3, 2]
    out = expand_rows(w, [3, 2], [3, 3])
    assert out.tolist() == [0, 1, 2, 3, 4, 3]          # new bias = lowest old bias of its head


def test_resume_widens_recurrent_checkpoint_and_keeps_old_logits(tmp_path):
    from sb3_contrib import RecurrentPPO
    m = RecurrentPPO("MlpLstmPolicy", Tiny([3, 2]), n_steps=16, batch_size=16, verbose=0, seed=0)
    m.num_timesteps = 1234
    m.save(tmp_path / "m.zip")
    new, expanded = resume(RecurrentPPO, tmp_path / "m.zip", Tiny([3, 3]), device="cpu")
    assert expanded and new.num_timesteps == 1234
    old_b = m.policy.action_net.bias.detach()
    new_b = new.policy.action_net.bias.detach()
    assert torch.allclose(new_b[:5], old_b) and torch.isclose(new_b[5], old_b[3:5].min())
    assert torch.allclose(new.policy.action_net.weight[:5], m.policy.action_net.weight)
    assert torch.count_nonzero(new.policy.action_net.weight[5]) == 0
    k = "lstm_actor.weight_ih_l0"
    assert torch.allclose(new.policy.state_dict()[k], m.policy.state_dict()[k])
    new.learn(32)                                       # trains in the new space


def test_resume_same_space_is_a_plain_load(tmp_path):
    from sb3_contrib import RecurrentPPO
    m = RecurrentPPO("MlpLstmPolicy", Tiny([3, 2]), n_steps=16, batch_size=16, verbose=0)
    m.save(tmp_path / "m.zip")
    _, expanded = resume(RecurrentPPO, tmp_path / "m.zip", Tiny([3, 2]), device="cpu")
    assert not expanded
