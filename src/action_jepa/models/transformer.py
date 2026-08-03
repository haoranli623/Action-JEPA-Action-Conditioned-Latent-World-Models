"""Action-conditioned causal latent Transformer dynamics."""

from __future__ import annotations
import torch
from torch import nn
from .dynamics import LatentDynamics
from .interfaces import DynamicsOutput, RolloutMode


class TransformerDynamics(LatentDynamics):
    """Fuse (current latent, commanded action, time) into one causal transition token."""
    action_conditioned = True

    def __init__(self, latent_dim: int, action_dim: int = 2, model_width: int = 256,
                 action_embedding_dim: int = 32, num_layers: int = 4, num_heads: int = 4,
                 feedforward_multiplier: int = 4, dropout: float = 0.0,
                 max_horizon: int = 64, seed: int = 0):
        super().__init__()
        if model_width % num_heads or min(num_layers, num_heads, max_horizon) <= 0:
            raise ValueError("Transformer width must divide by positive heads; layers/horizon must be positive")
        self.latent_projection = nn.Linear(latent_dim, model_width)
        self.action_encoder = nn.Sequential(nn.Linear(action_dim, action_embedding_dim), nn.SiLU(),
                                            nn.Linear(action_embedding_dim, model_width))
        self.position = nn.Parameter(torch.empty(max_horizon, model_width))
        layer = nn.TransformerEncoderLayer(model_width, num_heads, model_width * feedforward_multiplier,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(model_width), nn.Linear(model_width, latent_dim))
        self.max_horizon = max_horizon
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for name, parameter in self.named_parameters():
                if parameter.ndim > 1: nn.init.xavier_uniform_(parameter)
                elif "weight" in name: nn.init.ones_(parameter)
                else: nn.init.zeros_(parameter)

    @staticmethod
    def causal_mask(length: int, device: torch.device | None = None) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def _predict_sequence(self, latents: torch.Tensor, actions: torch.Tensor,
                          valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        length = latents.shape[1]
        if length > self.max_horizon: raise ValueError("rollout exceeds configured Transformer max_horizon")
        tokens = self.latent_projection(latents) + self.action_encoder(actions) + self.position[:length]
        padding = None if valid_mask is None else ~valid_mask.bool()
        encoded = self.transformer(tokens, mask=self.causal_mask(length, tokens.device),
                                   src_key_padding_mask=padding)
        return self.output(encoded)

    def predict_next(self, latent: torch.Tensor, action: torch.Tensor,
                     hidden_state: torch.Tensor | None = None) -> tuple[torch.Tensor, None]:
        del hidden_state
        return self._predict_sequence(latent[:, None], action[:, None])[:, 0], None

    def rollout(self, initial_latent: torch.Tensor, actions: torch.Tensor,
                mode: RolloutMode = "recurrent", teacher_latents: torch.Tensor | None = None,
                valid_mask: torch.Tensor | None = None) -> DynamicsOutput:
        if mode == "teacher_forced" and teacher_latents is None:
            raise ValueError("teacher-forced Transformer rollout requires target latents")
        mask = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device) if valid_mask is None else valid_mask.bool()
        inputs, predictions, current = [], [], initial_latent
        for step in range(actions.shape[1]):
            inputs.append(current)
            prefix_latents = torch.stack(inputs, dim=1)
            candidate = self._predict_sequence(prefix_latents, actions[:, :step + 1], mask[:, :step + 1])[:, -1]
            prediction = torch.where(mask[:, step, None], candidate, current)
            predictions.append(prediction)
            current = (torch.where(mask[:, step, None], teacher_latents[:, step], current)
                       if mode == "teacher_forced" else prediction)
        return DynamicsOutput(torch.stack(predictions, dim=1), mask, None, mode)
