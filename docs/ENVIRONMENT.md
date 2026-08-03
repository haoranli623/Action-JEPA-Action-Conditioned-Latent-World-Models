# Two-Room Environment and Dataset

## Coordinates and observations

Physics uses continuous `(x, y)` world coordinates, by default on `[0, 1] x [0, 1]`, with x rightward and y upward. Image arrays use `(row, column)` with row zero at the top. World-bound centers map to image-edge pixel centers; `world_to_pixel` returns floating coordinates and `pixel_to_world` is its inverse.

Observations are deterministic `float32` arrays shaped `[2, H, W]`. Channel 0 is the rasterized agent disk. Channel 1 contains the outer boundary and solid portions of the separating wall; the doorway is the gap. Physics operates on continuous geometry, never pixels.

## Physics

The agent is a disk. Boundary constraints inset the world rectangle by the agent radius. Solid wall rectangles are expanded by the radius, reducing disk collision to swept point-versus-rectangle intersection. Actions are clipped by Euclidean norm to `max_action_magnitude`. The supported response is `stop_at_contact`: move to immediately before the earliest boundary or wall contact and discard the remainder. This prevents tunneling and intentionally does not slide.

Collision types are stable integers: 0 none, 1 boundary, 2 interior wall. `StepResult` includes the clipped commanded action, actual displacement, new observation/state, collision fields, and episode termination.

## Layouts and splits

Layouts support vertical or horizontal separators, wall position/thickness, and doorway center/width. Validation requires two usable rooms and a doorway wider than the agent diameter with radius clearance at its ends. Seeded NumPy generators own all sampling.

Training wall/door supports and the corresponding held-out support are declared in dataset configs and rejected if inclusive ranges overlap. All eight required splits are generated. Normal/OOD splits use random exploration, wall validation uses collision seeking, training uses a configurable deterministic mixture of random/collision/door-crossing trajectories, long-horizon uses longer episodes, and planning supplies collision-free opposite-room start/goal pairs with a doorway heuristic trajectory. Policy weights control trajectory composition; realized collision and crossing transition rates are measured rather than assumed.

## Trajectory and storage schema

For T transitions, each record stores observations `[T+1,2,H,W]`, states `[T+1,2]`, clipped commands `[T,2]`, executed displacement `[T,2]`, collision flags/types `[T]`, numeric layout metadata `[orientation, wall_position, wall_thickness, doorway_center, doorway_width]`, optional goal `[2]` (`NaN` when absent), episode seed, and environment config identifier.

Datasets use deterministically named compressed NPZ shards and one JSON manifest. The manifest records generator/schema versions, resolved generation config, seed, counts, collision/crossing statistics, lengths, and ordered shard paths. `ShardedTrajectoryDataset` validates shards and loads one shard only when an indexed record is requested. Generated data is ignored by Git.

Generate the tiny fixture or CPU smoke dataset with:

```bash
python scripts/generate_dataset.py --config configs/data/tiny_fixture.json --output-dir /tmp/action_jepa_fixture
python scripts/generate_dataset.py --config configs/data/cpu_smoke.json
```

Large configs are specifications and are not executed automatically.
