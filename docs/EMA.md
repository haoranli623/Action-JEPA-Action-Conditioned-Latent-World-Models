# Target encoder and EMA

The target encoder is a deep copy of the initialized online encoder. Its parameters have `requires_grad=False`, it is omitted from optimizer groups, and `JEPA.train()` immediately restores it to evaluation mode. Ordinary target forwards cannot update BatchNorm buffers.

After each optimizer step, explicit EMA performs `target = m*target + (1-m)*online` under `torch.no_grad()`. Floating parameters and buffers follow this equation; non-floating buffers copy exactly. Constant or cosine-interpolated momentum schedules are deterministic and checkpoint their current step. No `.data` mutation is used.
