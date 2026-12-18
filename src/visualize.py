"""Панели реальной серии и карты ошибок для размеченных кадров."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .figures import error_map


def binary(mask, shape):
    if mask.shape != shape or mask.dtype not in (np.bool_, np.uint8) or mask.max() > 1:
        raise ValueError(f"Ожидалась маска 0/1 размера {shape}")
    return mask.astype(bool, copy=False)


def render_real(frames, masks, indices, output, limits):
    """Строка на каждый индекс. Диапазон яркости общий для всей серии."""
    masks = binary(masks, frames.shape)
    fig = Figure(figsize=(10.5, 3.28 * len(indices) + 1.15), layout="constrained")
    axes = fig.subplots(len(indices), 3, squeeze=False)
    color = "#00d6b2"
    for row, i in zip(axes, indices):
        frame, mask = frames[i], masks[i]
        for ax in (row[0], row[2]):
            ax.imshow(frame, cmap="gray", vmin=limits[0], vmax=limits[1], interpolation="nearest")
        row[1].imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
        overlay[mask] = (0, 214, 178, 185)
        row[2].imshow(overlay, interpolation="nearest")
        row[0].set_ylabel(f"Кадр {i}", fontsize=12)
        for ax in row:
            ax.set(xticks=[], yticks=[])
            ax.set_frame_on(False)
    for ax, title in zip(axes[0], ("Исходный кадр", "Маска", "Наложение")):
        ax.set_title(title, fontsize=12)
    fig.suptitle("Реальная серия  /  Сегментация филаментов", fontsize=16)
    label = f"Предсказание   •   Шкала яркости исходных кадров {limits[0]:.0f}–{limits[1]:.0f}"
    fig.legend(handles=[Patch(color=color, label=label)], loc="outside lower center", frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)


def display_range(frames):
    low, high = np.percentile(frames, [1, 99.9])
    return low, max(high, low + 1)


def render(frame: np.ndarray, prediction: np.ndarray, output: Path,
           truth: np.ndarray | None = None, *, record="Синтетика", index=0) -> None:
    if frame.ndim != 2 or not frame.size:
        raise ValueError("Ожидался непустой двумерный кадр")
    prediction = binary(prediction, frame.shape)
    if truth is None:
        render_real(frame[None], prediction[None], [0], output, display_range(frame))
        return
    truth = binary(truth, frame.shape)
    output.parent.mkdir(parents=True, exist_ok=True)
    error_map(frame, truth, {"Предсказание": prediction}, record, output, frame=index)
