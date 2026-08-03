"""Compact visual encoders for two-channel 64x64 semantic observations."""

from __future__ import annotations

from torch import nn
import torch

from .initialization import initialize_module, parameter_count


class SmallConvEncoder(nn.Module):
    def __init__(self, input_channels: int = 2, latent_dim: int = 128,
                 base_channels: int = 16, normalization: str = "group", seed: int = 0):
        super().__init__()
        if normalization not in ("group", "batch", "none"):
            raise ValueError("normalization must be group, batch, or none")

        def norm(channels: int) -> nn.Module:
            if normalization == "group":
                return nn.GroupNorm(min(8, channels), channels)
            if normalization == "batch":
                return nn.BatchNorm2d(channels)
            return nn.Identity()

        channels = (base_channels, base_channels * 2, base_channels * 4, base_channels * 4)
        layers: list[nn.Module] = []
        previous = input_channels
        for current in channels:
            layers.extend((nn.Conv2d(previous, current, 3, stride=2, padding=1), norm(current), nn.SiLU()))
            previous = current
        self.features = nn.Sequential(*layers)
        self.projection = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                        nn.Linear(channels[-1] * 4 * 4, latent_dim), nn.LayerNorm(latent_dim))
        self.latent_dim = latent_dim
        initialize_module(self, seed)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim not in (4, 5):
            raise ValueError("observations must have shape [B,C,H,W] or [B,T,C,H,W]")
        sequence = observations.ndim == 5
        if sequence:
            batch, time = observations.shape[:2]
            observations = observations.reshape(batch * time, *observations.shape[2:])
        latents = self.projection(self.features(observations.float()))
        return latents.reshape(batch, time, self.latent_dim) if sequence else latents

    @property
    def num_parameters(self) -> int:
        return parameter_count(self)
