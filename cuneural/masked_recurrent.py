"""Recurrent memory + state-dependent action masking in one algorithm (RecurrentPPO).

sb3-contrib offers MaskablePPO (masks, no memory) and RecurrentPPO (memory, no
masks). ``ReducedActions`` covers *static* masks exactly. This module covers
masks that may change every step:

* ``MaskInObs`` puts the env's current ``action_masks()`` into the observation
  (``{"image": frames, "mask": 0/1 vector}``), so the mask is stored in the
  rollout buffer together with the observation it belongs to.
* ``MaskedRecurrentPolicy`` is RecurrentPPO's multi-input LSTM policy with the
  logits of masked sub-actions set to a large negative value before the
  distribution is built: in ``forward`` (rollout sampling), ``get_distribution``
  (``predict``) and ``evaluate_actions`` (the PPO loss). Masked sub-actions get
  probability ~0 when acting and when training, as in MaskablePPO.

Use: ``RecurrentPPO(MaskedRecurrentPolicy, MaskInObs(env), ...)``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch as th
from sb3_contrib.common.recurrent.policies import RecurrentMultiInputActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.policies import ActorCriticPolicy

NEG = -1e8


class MaskInObs(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        n = int(np.sum(env.action_space.nvec))
        self.observation_space = gym.spaces.Dict({
            "image": env.observation_space,
            "mask": gym.spaces.Box(0.0, 1.0, (n,), dtype=np.float32)})

    def observation(self, obs):
        return {"image": obs, "mask": np.asarray(self.env.unwrapped.action_masks(), dtype=np.float32)}

    def action_masks(self):
        return self.env.unwrapped.action_masks()


class MaskedRecurrentPolicy(RecurrentMultiInputActorCriticPolicy):
    def _masked_dist(self, latent_pi: th.Tensor, obs: dict):
        logits = self.action_net(latent_pi)
        mask = obs["mask"].reshape(logits.shape) > 0.5
        return self.action_dist.proba_distribution(action_logits=th.where(mask, logits, th.full_like(logits, NEG)))

    def _latents(self, obs, lstm_states: RNNStates, episode_starts):
        features = self.extract_features(obs)
        pi_f, vf_f = (features, features) if self.share_features_extractor else features
        latent_pi, st_pi = self._process_sequence(pi_f, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, st_vf = self._process_sequence(vf_f, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
            st_vf = (st_pi[0].detach(), st_pi[1].detach())
        else:
            latent_vf, st_vf = self.critic(vf_f), st_pi
        return (self.mlp_extractor.forward_actor(latent_pi), self.mlp_extractor.forward_critic(latent_vf),
                RNNStates(st_pi, st_vf))

    def forward(self, obs, lstm_states: RNNStates, episode_starts, deterministic: bool = False):
        latent_pi, latent_vf, states = self._latents(obs, lstm_states, episode_starts)
        dist = self._masked_dist(latent_pi, obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, self.value_net(latent_vf), dist.log_prob(actions), states

    def get_distribution(self, obs, lstm_states, episode_starts):
        features = super(ActorCriticPolicy, self).extract_features(obs, self.pi_features_extractor)
        latent_pi, lstm_states = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
        return self._masked_dist(self.mlp_extractor.forward_actor(latent_pi), obs), lstm_states

    def evaluate_actions(self, obs, actions, lstm_states: RNNStates, episode_starts):
        latent_pi, latent_vf, _ = self._latents(obs, lstm_states, episode_starts)
        dist = self._masked_dist(latent_pi, obs)
        return self.value_net(latent_vf), dist.log_prob(actions), dist.entropy()
