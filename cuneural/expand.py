"""Resume a reduced-action checkpoint after a newly verified sub-action is enabled.

``ReducedActions`` (recurrent_masked) removes unverified sub-actions, so enabling one more (for
example ``right_click`` once eating is verified) makes a head one wider and the saved action
logits no longer fit. This loads the checkpoint into a model built for the new space and copies
every old logit row; each new sub-action starts with zero weights and the lowest old bias of its
head, so the policy keeps its behaviour and tries the new action rarely at first. The optimizer
state is reset (its shapes changed too).

Assumption, checked by the caller's mapping: new sub-actions are appended after the old ones in
their head, i.e. their index in the full action space is larger than every old allowed index of
that head (true for ``right_click`` after ``none``/``left_hold``).
"""

from __future__ import annotations

import numpy as np
import torch


def expand_rows(old: torch.Tensor, old_nvec, new_nvec) -> torch.Tensor:
    """Rows of a concatenated MultiDiscrete logit layer (weight or bias), widened per head."""
    parts, o = [], 0
    for on, nn_ in zip(old_nvec, new_nvec):
        block = old[o:o + on]
        o += on
        if nn_ < on:
            raise ValueError("a head got narrower; cannot expand")
        if nn_ > on:
            extra = torch.zeros((nn_ - on,) + tuple(block.shape[1:]), dtype=block.dtype)
            if block.dim() == 1:
                extra[:] = block.min()
            block = torch.cat([block, extra], 0)
        parts.append(block)
    return torch.cat(parts, 0)


def resume(cls, path, env, device="auto"):
    """Load ``path``; if only the action heads grew, widen the logits and keep everything else."""
    from stable_baselines3.common.save_util import load_from_zip_file
    data, params, _ = load_from_zip_file(path, device=device)
    old_space = data.get("action_space")
    new_space = env.action_space
    if old_space is None or not hasattr(old_space, "nvec") or np.array_equal(old_space.nvec, new_space.nvec):
        return cls.load(path, env=env, device=device), False
    old_nvec, new_nvec = np.asarray(old_space.nvec), np.asarray(new_space.nvec)
    if len(old_nvec) != len(new_nvec) or np.any(new_nvec < old_nvec):
        raise ValueError(f"cannot expand action space {old_nvec.tolist()} -> {new_nvec.tolist()}")
    # build a fresh model for the new space with the saved hyper-parameters, then copy weights
    kwargs = {k: data[k] for k in ("n_steps", "batch_size", "learning_rate", "ent_coef", "gamma",
                                   "gae_lambda", "clip_range", "n_epochs", "vf_coef", "max_grad_norm")
              if k in data}
    model = cls(data["policy_class"], env, device=device, policy_kwargs=data.get("policy_kwargs") or {},
                verbose=0, **kwargs)
    state = params["policy"]
    new_state = model.policy.state_dict()
    for k, v in state.items():
        if k not in new_state:
            continue
        if new_state[k].shape == v.shape:
            new_state[k] = v
        elif k.startswith("action_net."):
            new_state[k] = expand_rows(v, old_nvec, new_nvec)
        else:
            raise ValueError(f"unexpected shape change in {k}")
    model.policy.load_state_dict(new_state)
    model.num_timesteps = int(data.get("num_timesteps", 0))
    model._num_timesteps_at_start = model.num_timesteps
    return model, True
