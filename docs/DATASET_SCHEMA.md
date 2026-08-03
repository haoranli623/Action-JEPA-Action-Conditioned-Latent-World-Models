# Dataset Schema

A trajectory with `T` transitions stores observations/states at `T+1` times and commands, executed displacements, and collision labels at `T` transitions. Observation/state `t` precedes command `t`; command and collision `t` describe the transition to `t+1`; executed displacement equals `state[t+1]-state[t]`.

Layout is `[orientation, wall_position, wall_thickness, doorway_center, doorway_width]`, with `0=vertical`, `1=horizontal`. For vertical walls, position is x and doorway center is y; for horizontal walls, position is y and doorway center is x. Collision codes are `0=none`, `1=boundary`, `2=interior wall` and have no direction.

For start transition `s`, context `C`, and horizon `H`, a window contains states/frames `s ... s+C+H-1` and transitions `s ... s+C+H-2`. Context ends at `s+C-1`; target `k` is `s+C-1+k`, reached using the first `k` prediction actions. Explicit context fields never contain target frames. Windows are enumerated within one episode and cannot cross boundaries.
