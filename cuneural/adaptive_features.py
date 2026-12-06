"""Spatial and numeric feature encoders for adaptive survival PPO.

SB3 preprocesses the uint8 image to [0,1]. The structured terrain grid is
already float32 in [0,1], row-major with four channels per tile.
"""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN


class AdaptiveExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=320)
        spaces=observation_space.spaces
        self.image_encoder=NatureCNN(spaces["image"],features_dim=128)
        self.state_encoder=nn.Sequential(nn.Linear(spaces["state"].shape[0],128),
            nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.terrain_encoder=nn.Sequential(nn.Conv2d(4,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.SiLU(),nn.Flatten(),
            nn.Linear(32*5*5,96),nn.SiLU())

    def forward(self, obs):
        grid=obs["terrain"].reshape(-1,9,9,4).permute(0,3,1,2)
        return torch.cat((self.image_encoder(obs["image"]),
                          self.state_encoder(obs["state"]),
                          self.terrain_encoder(grid)),dim=1)
