from __future__ import annotations
import torch
from action_jepa.models import JEPA


@torch.no_grad()
def action_sensitivity(model: JEPA, context: torch.Tensor, targets: torch.Tensor,
                       actions: torch.Tensor, mask: torch.Tensor, seed: int = 0) -> dict[str, float]:
    generator = torch.Generator(device=actions.device).manual_seed(seed)
    # Keep every perturbation inside the empirical action convention used by
    # the batch.  The previous [-1, 1] random control was over 12x larger than
    # the research environment's 0.08 action limit and therefore measured an
    # out-of-distribution response rather than action sensitivity.
    flat_norms = actions.norm(dim=-1)
    action_limit = float(flat_norms.max())
    random = torch.randn(actions.shape, generator=generator, device=actions.device,
                         dtype=actions.dtype)
    random_norms = random.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    random_radii = torch.rand((*actions.shape[:-1], 1), generator=generator,
                              device=actions.device, dtype=actions.dtype).sqrt()
    random = random / random_norms * random_radii * action_limit
    variants = {"correct": actions, "shuffled": actions.flip(0), "zero": torch.zeros_like(actions),
                "sign_flipped": -actions, "random": random}
    target_latents = model.encode_targets(targets)
    values = {}
    for name, variant in variants.items():
        prediction = model(context, targets, variant, mask, "recurrent").predicted_latents
        values[name] = float(((prediction - target_latents).square().mean(dim=-1) * mask).sum() / mask.sum().clamp_min(1))
    baseline = values["correct"]
    result = {name: value if name == "correct" else value - baseline
              for name, value in values.items()}
    result["action_limit"] = action_limit
    return result
