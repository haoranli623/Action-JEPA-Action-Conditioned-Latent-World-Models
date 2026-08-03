"""Deterministic continuous two-room environment.

Physics uses continuous world coordinates with x increasing right and y increasing up.
Arrays use row 0 at the top, so raster row decreases as world y increases.  Collision
response stops immediately before first swept contact; rendering is never consulted by
physics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
Orientation = Literal["vertical", "horizontal"]


class CollisionType(IntEnum):
    NONE = 0
    BOUNDARY = 1
    INTERIOR_WALL = 2


@dataclass(frozen=True)
class Range:
    low: float
    high: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.low, self.high]).all() or self.low > self.high:
            raise ValueError(f"Invalid range [{self.low}, {self.high}]")

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high)) if self.low < self.high else self.low

    def overlaps(self, other: "Range") -> bool:
        return max(self.low, other.low) <= min(self.high, other.high)


@dataclass(frozen=True)
class LayoutRanges:
    wall_position: Range
    doorway_center: Range
    doorway_width: Range


@dataclass(frozen=True)
class EnvironmentConfig:
    resolution: tuple[int, int] = (64, 64)
    world_bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    wall_orientation: Orientation = "vertical"
    wall_thickness: float = 0.025
    agent_radius: float = 0.025
    max_action_magnitude: float = 0.12
    episode_length: int = 32
    boundary_render_thickness: float = 0.0125
    contact_epsilon: float = 1e-6
    collision_response: str = "stop_at_contact"
    seed: int = 0

    def __post_init__(self) -> None:
        h, w = self.resolution
        xmin, xmax, ymin, ymax = self.world_bounds
        if h < 8 or w < 8:
            raise ValueError("resolution dimensions must be at least 8")
        if not (xmin < xmax and ymin < ymax):
            raise ValueError("world_bounds must be (xmin < xmax, ymin < ymax)")
        if self.wall_orientation not in ("vertical", "horizontal"):
            raise ValueError("wall_orientation must be 'vertical' or 'horizontal'")
        if self.collision_response != "stop_at_contact":
            raise ValueError("only stop_at_contact collision response is supported")
        if self.agent_radius <= 0 or self.wall_thickness <= 0:
            raise ValueError("agent_radius and wall_thickness must be positive")
        if self.max_action_magnitude <= 0 or self.episode_length <= 0:
            raise ValueError("action magnitude and episode length must be positive")
        if 2 * self.agent_radius >= min(xmax - xmin, ymax - ymin):
            raise ValueError("agent does not fit inside world bounds")

    @property
    def config_id(self) -> str:
        fields = asdict(self)
        return "two_room_v1:" + ":".join(f"{key}={fields[key]}" for key in sorted(fields))


@dataclass(frozen=True)
class Layout:
    orientation: Orientation
    wall_position: float
    wall_thickness: float
    doorway_center: float
    doorway_width: float

    def to_array(self) -> FloatArray:
        orientation = 0.0 if self.orientation == "vertical" else 1.0
        return np.asarray(
            [orientation, self.wall_position, self.wall_thickness, self.doorway_center, self.doorway_width],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class EnvState:
    position: FloatArray
    step_index: int


@dataclass(frozen=True)
class StepResult:
    observation: FloatArray
    state: EnvState
    commanded_action: FloatArray
    executed_displacement: FloatArray
    collision: bool
    collision_type: CollisionType
    terminated: bool


def sample_layout(
    config: EnvironmentConfig, ranges: LayoutRanges, rng: np.random.Generator
) -> Layout:
    layout = Layout(
        orientation=config.wall_orientation,
        wall_position=ranges.wall_position.sample(rng),
        wall_thickness=config.wall_thickness,
        doorway_center=ranges.doorway_center.sample(rng),
        doorway_width=ranges.doorway_width.sample(rng),
    )
    validate_layout(config, layout)
    return layout


def validate_layout(config: EnvironmentConfig, layout: Layout) -> None:
    xmin, xmax, ymin, ymax = config.world_bounds
    cross_min, cross_max = (ymin, ymax) if layout.orientation == "vertical" else (xmin, xmax)
    axis_min, axis_max = (xmin, xmax) if layout.orientation == "vertical" else (ymin, ymax)
    half_wall = layout.wall_thickness / 2
    half_door = layout.doorway_width / 2
    clearance = config.agent_radius
    if layout.orientation != config.wall_orientation:
        raise ValueError("layout orientation differs from environment configuration")
    if not (axis_min + clearance + half_wall < layout.wall_position < axis_max - clearance - half_wall):
        raise ValueError("wall position leaves an invalid room")
    if layout.doorway_width <= 2 * config.agent_radius:
        raise ValueError("doorway must be wider than the agent diameter")
    if not (
        cross_min + clearance + half_door < layout.doorway_center
        < cross_max - clearance - half_door
    ):
        raise ValueError("doorway plus agent clearance must lie within the wall span")


class TwoRoomEnv:
    """Continuous deterministic simulator with local NumPy RNG state."""

    def __init__(self, config: EnvironmentConfig, layout: Layout | None = None):
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        self.layout = layout or sample_layout(
            config,
            LayoutRanges(Range(0.5, 0.5), Range(0.5, 0.5), Range(0.25, 0.25)),
            self._rng,
        )
        validate_layout(config, self.layout)
        self._state = EnvState(np.zeros(2, dtype=np.float32), 0)
        self.reset()

    def reset(self, *, seed: int | None = None, position: NDArray[np.floating] | None = None) -> FloatArray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        pos = self.sample_valid_state() if position is None else self._position_array(position)
        if not self.is_valid_position(pos):
            raise ValueError(f"reset position is not collision-free: {pos.tolist()}")
        self._state = EnvState(pos.copy(), 0)
        return self.render_observation()

    def get_state(self) -> EnvState:
        return EnvState(self._state.position.copy(), self._state.step_index)

    def set_state(self, state: EnvState | NDArray[np.floating]) -> None:
        if isinstance(state, EnvState):
            position, step_index = self._position_array(state.position), state.step_index
        else:
            position, step_index = self._position_array(state), self._state.step_index
        if step_index < 0 or not self.is_valid_position(position):
            raise ValueError("state must be nonnegative and collision-free")
        self._state = EnvState(position.copy(), int(step_index))

    def get_layout_metadata(self) -> dict[str, Any]:
        return asdict(self.layout)

    def sample_random_action(self) -> FloatArray:
        angle = self._rng.uniform(0.0, 2.0 * np.pi)
        radius = self.config.max_action_magnitude * np.sqrt(self._rng.uniform())
        return np.asarray([np.cos(angle) * radius, np.sin(angle) * radius], dtype=np.float32)

    def sample_valid_state(self, *, room: int | None = None, max_attempts: int = 10_000) -> FloatArray:
        if room not in (None, 0, 1):
            raise ValueError("room must be None, 0, or 1")
        xmin, xmax, ymin, ymax = self._center_bounds()
        for _ in range(max_attempts):
            point = self._rng.uniform([xmin, ymin], [xmax, ymax]).astype(np.float32)
            if self.is_valid_position(point) and (room is None or self.room_index(point) == room):
                return point
        raise RuntimeError("failed to sample a valid state; check layout clearances")

    def room_index(self, position: NDArray[np.floating]) -> int:
        p = self._position_array(position)
        axis = 0 if self.layout.orientation == "vertical" else 1
        return int(p[axis] >= self.layout.wall_position)

    def is_valid_position(self, position: NDArray[np.floating]) -> bool:
        p = self._position_array(position)
        xmin, xmax, ymin, ymax = self._center_bounds()
        eps = self.config.contact_epsilon
        if not (xmin - eps <= p[0] <= xmax + eps and ymin - eps <= p[1] <= ymax + eps):
            return False
        return not any(self._point_rect_distance(p, rect) < self.config.agent_radius - eps for rect in self._physical_wall_rects())

    def step(self, action: NDArray[np.floating]) -> StepResult:
        command = self._position_array(action)
        norm = float(np.linalg.norm(command))
        if norm > self.config.max_action_magnitude:
            command = command * (self.config.max_action_magnitude / norm)
        start = self._state.position.astype(np.float64)
        delta = command.astype(np.float64)
        contact_t, kind = self._first_contact(start, delta)
        if kind != CollisionType.NONE:
            travel_t = max(0.0, contact_t - self.config.contact_epsilon / max(norm, 1.0))
            next_position = start + travel_t * delta
        else:
            next_position = start + delta
        next_position = next_position.astype(np.float32)
        executed = (next_position - self._state.position).astype(np.float32)
        step_index = self._state.step_index + 1
        self._state = EnvState(next_position, step_index)
        return StepResult(
            observation=self.render_observation(),
            state=self.get_state(),
            commanded_action=command.astype(np.float32),
            executed_displacement=executed,
            collision=kind != CollisionType.NONE,
            collision_type=kind,
            terminated=step_index >= self.config.episode_length,
        )

    def world_to_pixel(self, position: NDArray[np.floating]) -> tuple[float, float]:
        """Return floating (row, column), with world-bound centers at image edges."""
        x, y = self._position_array(position)
        xmin, xmax, ymin, ymax = self.config.world_bounds
        h, w = self.config.resolution
        col = (x - xmin) / (xmax - xmin) * (w - 1)
        row = (ymax - y) / (ymax - ymin) * (h - 1)
        return float(row), float(col)

    def pixel_to_world(self, row: float, col: float) -> FloatArray:
        h, w = self.config.resolution
        if not (0 <= row <= h - 1 and 0 <= col <= w - 1):
            raise ValueError("pixel coordinate lies outside image")
        xmin, xmax, ymin, ymax = self.config.world_bounds
        x = xmin + col / (w - 1) * (xmax - xmin)
        y = ymax - row / (h - 1) * (ymax - ymin)
        return np.asarray([x, y], dtype=np.float32)

    def render_observation(self) -> FloatArray:
        h, w = self.config.resolution
        xmin, xmax, ymin, ymax = self.config.world_bounds
        xs = np.linspace(xmin, xmax, w, dtype=np.float32)
        ys = np.linspace(ymax, ymin, h, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        agent = (xx - self._state.position[0]) ** 2 + (yy - self._state.position[1]) ** 2 <= self.config.agent_radius**2
        b = self.config.boundary_render_thickness
        geometry = (xx <= xmin + b) | (xx >= xmax - b) | (yy <= ymin + b) | (yy >= ymax - b)
        half_t = self.layout.wall_thickness / 2
        half_d = self.layout.doorway_width / 2
        if self.layout.orientation == "vertical":
            geometry |= (np.abs(xx - self.layout.wall_position) <= half_t) & (
                np.abs(yy - self.layout.doorway_center) >= half_d
            )
        else:
            geometry |= (np.abs(yy - self.layout.wall_position) <= half_t) & (
                np.abs(xx - self.layout.doorway_center) >= half_d
            )
        return np.stack([agent, geometry]).astype(np.float32)

    def _position_array(self, value: NDArray[np.floating]) -> FloatArray:
        array = np.asarray(value, dtype=np.float32)
        if array.shape != (2,) or not np.isfinite(array).all():
            raise ValueError("position/action must be a finite shape-(2,) vector")
        return array

    def _center_bounds(self) -> tuple[float, float, float, float]:
        xmin, xmax, ymin, ymax = self.config.world_bounds
        r = self.config.agent_radius
        return xmin + r, xmax - r, ymin + r, ymax - r

    def _physical_wall_rects(self) -> list[tuple[float, float, float, float]]:
        xmin, xmax, ymin, ymax = self.config.world_bounds
        half_t, half_d = self.layout.wall_thickness / 2, self.layout.doorway_width / 2
        p, d = self.layout.wall_position, self.layout.doorway_center
        if self.layout.orientation == "vertical":
            return [(p - half_t, p + half_t, ymin, d - half_d), (p - half_t, p + half_t, d + half_d, ymax)]
        return [(xmin, d - half_d, p - half_t, p + half_t), (d + half_d, xmax, p - half_t, p + half_t)]

    def _expanded_wall_rects(self) -> list[tuple[float, float, float, float]]:
        r = self.config.agent_radius
        return [(x0 - r, x1 + r, y0 - r, y1 + r) for x0, x1, y0, y1 in self._physical_wall_rects()]

    @staticmethod
    def _point_strictly_inside(point: NDArray[np.floating], rect: tuple[float, float, float, float], eps: float) -> bool:
        x0, x1, y0, y1 = rect
        return x0 + eps < point[0] < x1 - eps and y0 + eps < point[1] < y1 - eps

    def _first_contact(self, start: NDArray[np.float64], delta: NDArray[np.float64]) -> tuple[float, CollisionType]:
        if np.allclose(delta, 0.0):
            return 1.0, CollisionType.NONE
        best_t, best_kind = 2.0, CollisionType.NONE
        xmin, xmax, ymin, ymax = self._center_bounds()
        for axis, low, high in ((0, xmin, xmax), (1, ymin, ymax)):
            if delta[axis] > 0 and start[axis] + delta[axis] > high:
                t = (high - start[axis]) / delta[axis]
                if t < best_t:
                    best_t, best_kind = max(0.0, t), CollisionType.BOUNDARY
            elif delta[axis] < 0 and start[axis] + delta[axis] < low:
                t = (low - start[axis]) / delta[axis]
                if t < best_t:
                    best_t, best_kind = max(0.0, t), CollisionType.BOUNDARY
        for rect in self._physical_wall_rects():
            entry = self._swept_disk_rect_entry(start, delta, rect)
            if entry is not None and entry < best_t:
                best_t, best_kind = entry, CollisionType.INTERIOR_WALL
        return (best_t, best_kind) if best_kind != CollisionType.NONE else (1.0, CollisionType.NONE)

    @staticmethod
    def _segment_rect_entry(
        start: NDArray[np.float64], delta: NDArray[np.float64], rect: tuple[float, float, float, float]
    ) -> float | None:
        lows = (rect[0], rect[2])
        highs = (rect[1], rect[3])
        enter, leave = 0.0, 1.0
        for axis in range(2):
            if abs(delta[axis]) < 1e-15:
                if start[axis] < lows[axis] or start[axis] > highs[axis]:
                    return None
                continue
            t0 = (lows[axis] - start[axis]) / delta[axis]
            t1 = (highs[axis] - start[axis]) / delta[axis]
            enter, leave = max(enter, min(t0, t1)), min(leave, max(t0, t1))
            if enter > leave:
                return None
        return float(enter) if 0.0 <= enter <= 1.0 else None

    @staticmethod
    def _point_rect_distance(
        point: NDArray[np.floating], rect: tuple[float, float, float, float]
    ) -> float:
        x0, x1, y0, y1 = rect
        dx = max(x0 - float(point[0]), 0.0, float(point[0]) - x1)
        dy = max(y0 - float(point[1]), 0.0, float(point[1]) - y1)
        return float(np.hypot(dx, dy))

    def _swept_disk_rect_entry(
        self,
        start: NDArray[np.float64],
        delta: NDArray[np.float64],
        rect: tuple[float, float, float, float],
    ) -> float | None:
        """Exact first contact between a moving disk center and an axis-aligned rectangle."""
        x0, x1, y0, y1 = rect
        radius = self.config.agent_radius
        candidates: list[float] = []
        speed = max(float(np.linalg.norm(delta)), self.config.contact_epsilon)
        time_tolerance = self.config.contact_epsilon / speed

        def add_face_candidate(t: float, coordinate: float, low: float, high: float) -> None:
            if -time_tolerance <= t <= 1.0 and low <= coordinate <= high:
                candidates.append(max(0.0, float(t)))

        # Contacts with the four offset face segments.
        if delta[0] > 0:
            t = (x0 - radius - start[0]) / delta[0]
            y = start[1] + t * delta[1]
            add_face_candidate(float(t), float(y), y0, y1)
        elif delta[0] < 0:
            t = (x1 + radius - start[0]) / delta[0]
            y = start[1] + t * delta[1]
            add_face_candidate(float(t), float(y), y0, y1)
        if delta[1] > 0:
            t = (y0 - radius - start[1]) / delta[1]
            x = start[0] + t * delta[0]
            add_face_candidate(float(t), float(x), x0, x1)
        elif delta[1] < 0:
            t = (y1 + radius - start[1]) / delta[1]
            x = start[0] + t * delta[0]
            add_face_candidate(float(t), float(x), x0, x1)

        # Contacts with the quarter-circle arcs around rectangle corners.
        speed_sq = float(np.dot(delta, delta))
        if speed_sq > 0:
            for cx, cy, sx, sy in (
                (x0, y0, -1, -1), (x0, y1, -1, 1),
                (x1, y0, 1, -1), (x1, y1, 1, 1),
            ):
                relative = start - np.asarray([cx, cy], dtype=np.float64)
                b = 2.0 * float(np.dot(relative, delta))
                c = float(np.dot(relative, relative) - radius * radius)
                discriminant = b * b - 4.0 * speed_sq * c
                if discriminant < 0:
                    continue
                root = (-b - np.sqrt(max(0.0, discriminant))) / (2.0 * speed_sq)
                if -time_tolerance <= root <= 1:
                    contact = start + root * delta
                    inward_speed = float(np.dot(contact - np.asarray([cx, cy]), delta))
                    if (
                        sx * (contact[0] - cx) >= -1e-12
                        and sy * (contact[1] - cy) >= -1e-12
                        and inward_speed <= self.config.contact_epsilon * speed
                    ):
                        candidates.append(max(0.0, float(root)))
        return min(candidates) if candidates else None
