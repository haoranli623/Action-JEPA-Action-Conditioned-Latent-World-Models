# Geometric Augmentation

World x increases right and y increases upward; image columns increase right and rows downward. One transform selected from `(seed,sample_index)` applies to every frame and geometric field.

For bounds `[xmin,xmax] x [ymin,ymax]`, horizontal reflection maps coordinates to `(xmin+xmax-x,y)`, vectors to `(-dx,dy)`, and flips columns. Vertical reflection maps coordinates to `(x,ymin+ymax-y)`, vectors to `(dx,-dy)`, and flips rows. Rotation by 180 degrees applies both. States, actions, displacement, finite goals, observations, wall position, and doorway center follow these equations. Thickness, width, orientation, collision flags, and non-directional collision type remain invariant.

For vertical walls, horizontal reflection changes wall x and vertical reflection changes doorway y; horizontal walls reverse those roles. Tests enforce double-transform round trips, displacement equivariance, direct-render equality, valid layouts, consistent frames, and deterministic selection. Cropping, RGB jitter, per-frame randomness, and 90-degree rotation are unsupported.
