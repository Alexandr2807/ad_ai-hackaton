"""Accessible maps for frame 14 and paired Dice differences."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch


def example_ids(records, a1):
    rows = sorted((r for r in records if r["method"] == a1),
                  key=lambda r: (r["dice"], r["record_id"]))
    if len(rows) != 18:
        raise ValueError("Expected 18 held-out records")
    return [rows[k]["record_id"] for k in (0, 8, 17)]


def differences(records, a1, path):
    rows = sorted((r for r in records if r["method"] == a1), key=lambda r: r["delta_dice"])
    fig = Figure(figsize=(8, 6), layout="constrained")
    ax = fig.subplots()
    values = [r["delta_dice"] for r in rows]
    ax.barh(range(len(rows)), values, color=["#12618D" if x >= 0 else "#BA5100" for x in values])
    ax.set_yticks(range(len(rows)), [r["record_id"] for r in rows])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(f"Изменение Dice по записям · {rows[0]['split']}", loc="left")
    ax.set_xlabel(f"{a1} − A0     |     слева хуже, справа лучше")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(path, dpi=145)


def error_map(image, truth, masks, rid, path, frame=14):
    # Categories are also shown separately so the reader need not distinguish hues.
    colors = ["#111827", "#eeeeee", "#ffad32", "#56b4e9"]
    labels = ["TN · фон", "TP · найдено", "FP · лишнее", "FN · пропуск"]
    fig = Figure(figsize=(12, 3.25 * len(masks) + 1), layout="constrained")
    axes = fig.subplots(len(masks), 4, squeeze=False)
    for line, (method, pred) in zip(axes, masks.items()):
        classes = np.zeros(truth.shape, dtype=np.uint8)
        classes[pred & truth] = 1
        classes[pred & ~truth] = 2
        classes[~pred & truth] = 3
        line[0].imshow(image, cmap="gray")
        palette = np.array([list(bytes.fromhex(c[1:])) for c in colors], dtype=np.uint8)
        line[1].imshow(palette[classes], interpolation="nearest")
        for ax, code in zip(line[2:], (2, 3)):
            ax.imshow(classes == code, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for ax, label in zip(line, ("Кадр", method, f"FP · {(classes==2).sum()} пикс.",
                                    f"FN · {(classes==3).sum()} пикс.")):
            ax.set_title(label, fontsize=11)
            ax.set_axis_off()
    fig.suptitle(f"{rid}   /   кадр {frame}     ·     ошибки сегментации", fontsize=15)
    handles = [Patch(color=color, label=label) for color, label in zip(colors, labels)]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(path, dpi=160)
