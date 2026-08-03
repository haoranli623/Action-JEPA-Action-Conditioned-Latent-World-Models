"""Action-agnostic MLP, action-conditioned MLP, and GRU latent dynamics."""

from __future__ import annotations

from torch import nn
import torch

from .initialization import initialize_module, parameter_count
from .interfaces import DynamicsOutput, RolloutMode


class LatentDynamics(nn.Module):
    action_conditioned: bool

    def predict_next(self, latent: torch.Tensor, action: torch.Tensor,
                     hidden_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError

    def rollout(self, initial_latent: torch.Tensor, actions: torch.Tensor,
                mode: RolloutMode = "recurrent", teacher_latents: torch.Tensor | None = None,
                valid_mask: torch.Tensor | None = None) -> DynamicsOutput:
        if actions.ndim != 3 or initial_latent.ndim != 2:
            raise ValueError("initial_latent/actions must be [B,D] and [B,H,A]")
        if mode == "teacher_forced" and (teacher_latents is None or teacher_latents.shape[:2] != actions.shape[:2]):
            raise ValueError("teacher_forced rollout requires teacher_latents [B,H,D]")
        mask = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device) if valid_mask is None else valid_mask.bool()
        current, hidden = initial_latent, None
        predictions, hidden_states = [], []
        for step in range(actions.shape[1]):
            candidate, candidate_hidden = self.predict_next(current, actions[:, step], hidden)
            active = mask[:, step, None]
            # Invalid actions cannot change the carried recurrent state.
            prediction = torch.where(active, candidate, current)
            if candidate_hidden is not None and hidden is not None:
                candidate_hidden = torch.where(active, candidate_hidden, hidden)
            predictions.append(prediction)
            if candidate_hidden is not None:
                hidden_states.append(candidate_hidden)
            hidden = candidate_hidden
            if mode == "teacher_forced":
                current = torch.where(active, teacher_latents[:, step], current)  # type: ignore[index]
            else:
                current = prediction
        stacked = torch.stack(predictions, dim=1)
        hidden_stack = torch.stack(hidden_states, dim=1) if hidden_states else None
        return DynamicsOutput(stacked, mask, hidden_stack, mode)

    @property
    def num_parameters(self) -> int:
        return parameter_count(self)


class MLPDynamics(LatentDynamics):
    def __init__(self, latent_dim: int, action_dim: int = 2, hidden_dim: int = 256,
                 action_conditioned: bool = True, action_embedding_dim: int = 32, seed: int = 0):
        super().__init__()
        self.action_conditioned = action_conditioned
        self.action_encoder = (nn.Sequential(nn.Linear(action_dim, action_embedding_dim), nn.SiLU())
                               if action_conditioned else None)
        input_dim = latent_dim + (action_embedding_dim if action_conditioned else 0)
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim))
        initialize_module(self, seed)

    def predict_next(self, latent: torch.Tensor, action: torch.Tensor,
                     hidden_state: torch.Tensor | None = None) -> tuple[torch.Tensor, None]:
        del hidden_state
        features = latent
        if self.action_encoder is not None:
            features = torch.cat((latent, self.action_encoder(action)), dim=-1)
        return self.network(features), None


class GRUDynamics(LatentDynamics):
    action_conditioned = True

    def __init__(self, latent_dim: int, action_dim: int = 2, hidden_dim: int | None = None,
                 action_embedding_dim: int = 32, seed: int = 0):
        super().__init__()
        self.hidden_dim = hidden_dim or latent_dim
        self.action_encoder = nn.Sequential(nn.Linear(action_dim, action_embedding_dim), nn.SiLU())
        self.hidden_init = nn.Linear(latent_dim, self.hidden_dim)
        self.cell = nn.GRUCell(latent_dim + action_embedding_dim, self.hidden_dim)
        self.output = nn.Linear(self.hidden_dim, latent_dim)
        initialize_module(self, seed)

    def predict_next(self, latent: torch.Tensor, action: torch.Tensor,
                     hidden_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = torch.tanh(self.hidden_init(latent)) if hidden_state is None else hidden_state
        hidden = self.cell(torch.cat((latent, self.action_encoder(action)), dim=-1), hidden)
        return self.output(hidden), hidden
