"""Whole-window geometric transforms for two-room trajectories."""

from __future__ import annotations

from dataclasses import replace
from enum import IntEnum
from typing import Any, Mapping

import numpy as np

from action_jepa.envs import EnvironmentConfig, Layout, TwoRoomEnv, validate_layout


class GeometricTransform(IntEnum):
    IDENTITY = 0
    HORIZONTAL = 1
    VERTICAL = 2
    ROTATE_180 = 3


def choose_transform(probabilities: Mapping[str, float], seed: int, sample_index: int) -> GeometricTransform:
    names = [member.name.lower() for member in GeometricTransform]
    weights = np.asarray([float(probabilities.get(name, 0.0)) for name in names], dtype=np.float64)
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("augmentation probabilities must be nonnegative with positive sum")
    rng = np.random.default_rng(np.random.SeedSequence([seed, sample_index]))
    return GeometricTransform(int(rng.choice(len(names), p=weights / weights.sum())))


def transform_window(sample: dict[str, Any], transform: GeometricTransform, world_bounds: tuple[float, float, float, float]) -> dict[str, Any]:
    """Return a copy with one transform applied to every temporal/geometric field."""
    result = {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value for key, value in sample.items()}
    if transform == GeometricTransform.IDENTITY:
        result["augmentation"] = int(transform)
        return result
    flip_x = transform in (GeometricTransform.HORIZONTAL, GeometricTransform.ROTATE_180)
    flip_y = transform in (GeometricTransform.VERTICAL, GeometricTransform.ROTATE_180)
    if flip_x:
        result["observations"] = np.flip(result["observations"], axis=-1).copy()
    if flip_y:
        result["observations"] = np.flip(result["observations"], axis=-2).copy()
    xmin, xmax, ymin, ymax = world_bounds
    for field in ("states", "goal"):
        value = result[field]
        finite = np.isfinite(value)
        if flip_x:
            value[..., 0] = np.where(finite[..., 0], xmin + xmax - value[..., 0], value[..., 0])
        if flip_y:
            value[..., 1] = np.where(finite[..., 1], ymin + ymax - value[..., 1], value[..., 1])
    for field in ("commanded_actions", "executed_displacements"):
        if flip_x:
            result[field][..., 0] *= -1
        if flip_y:
            result[field][..., 1] *= -1
    layout = result["layout_metadata"]
    vertical = int(round(float(layout[0]))) == 0
    if vertical:
        if flip_x:
            layout[1] = xmin + xmax - layout[1]
        if flip_y:
            layout[3] = ymin + ymax - layout[3]
    else:
        if flip_y:
            layout[1] = ymin + ymax - layout[1]
        if flip_x:
            layout[3] = xmin + xmax - layout[3]
    result["augmentation"] = int(transform)
    return result


def validate_render_equivalence(sample: dict[str, Any], environment: EnvironmentConfig) -> None:
    layout_array = sample["layout_metadata"]
    layout = Layout(
        "vertical" if int(round(float(layout_array[0]))) == 0 else "horizontal",
        float(layout_array[1]), float(layout_array[2]), float(layout_array[3]), float(layout_array[4]),
    )
    config = replace(environment, wall_orientation=layout.orientation)
    validate_layout(config, layout)
    env = TwoRoomEnv(config, layout)
    for state, expected in zip(sample["states"], sample["observations"]):
        env.set_state(state)
        if not np.array_equal(env.render_observation(), expected):
            raise ValueError("transformed observation does not match direct rendering")
