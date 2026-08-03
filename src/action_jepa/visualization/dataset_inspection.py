"""Optional original/augmented semantic-window montage."""

from __future__ import annotations

from pathlib import Path

from action_jepa.data.dataset import SequenceWindowDataset


def save_comparison(dataset: SequenceWindowDataset, output: str | Path, index: int = 0) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    original = dataset.numpy_sample(index, augment=False)["observations"]
    augmented = dataset.numpy_sample(index, augment=True)["observations"]
    count = min(6, len(original))
    figure, axes = plt.subplots(2, count, figsize=(2 * count, 4), squeeze=False)
    for column in range(count):
        for row, frames in enumerate((original, augmented)):
            axes[row, column].imshow(frames[column, 1], cmap="gray", vmin=0, vmax=1)
            axes[row, column].contour(frames[column, 0], levels=[0.5], colors=["tab:red"])
            axes[row, column].axis("off")
    axes[0, 0].set_title("original")
    axes[1, 0].set_title("transformed")
    figure.tight_layout()
    figure.savefig(output, dpi=120)
    plt.close(figure)
    return True
