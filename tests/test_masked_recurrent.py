import numpy as np

from cuneural.survival_env import SurvivalEnv
from tests.test_survival_env import CFG


class FlipMask(SurvivalEnv):
    """Mock env whose mask changes every step (forbids 'right' on odd steps, 'left' on even)."""

    def action_masks(self):
        m = super().action_masks().copy()
        m[1 + (self.steps % 2)] = False      # head 0 is move: none/left/right
        return m


def test_recurrent_policy_respects_a_changing_mask():
    from sb3_contrib import RecurrentPPO
    from cuneural.masked_recurrent import MaskedRecurrentPolicy, MaskInObs
    env = MaskInObs(FlipMask(dict(CFG, episode_steps=40)))
    model = RecurrentPPO(MaskedRecurrentPolicy, env, n_steps=32, batch_size=32, n_epochs=1, seed=0,
                         policy_kwargs={"lstm_hidden_size": 32}, device="cpu")
    model.learn(64)
    obs, _ = env.reset(seed=1)
    state, start = None, np.ones((1,), dtype=bool)
    for _ in range(60):
        forbidden = 1 + (env.unwrapped.steps % 2)
        a, state = model.predict(obs, state=state, episode_start=start, deterministic=False)
        start = np.zeros((1,), dtype=bool)
        assert a[0] != forbidden
        obs, _, term, trunc, info = env.step(a)
        assert info["masked_refusals"] == 0
        if term or trunc:
            obs, _ = env.reset()
            start = np.ones((1,), dtype=bool)
