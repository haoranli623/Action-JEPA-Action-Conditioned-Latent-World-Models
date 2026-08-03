# Results and aggregation schema

Result schema version 1 requires experiment ID, run ID, model, seed, split, checkpoint step, horizon, and status plus object-valued groups: loss, representation, rollout, action sensitivity, coordinate probe, collision probe, efficiency, and provenance.

Aggregation rejects unknown/incompatible schemas, records failed and unavailable runs, preserves source paths, and never replaces missing values with zero. It writes JSON, CSV, and Markdown. Mean and sample standard deviation are emitted only from available compatible values; one seed therefore has no standard deviation.

Probe artifacts are a documented compatibility extension alongside result schema 1. They preserve the same run/checkpoint provenance and add explicit source/alignment fields; teacher-forced probe values may never be merged into inference-valid summaries.
