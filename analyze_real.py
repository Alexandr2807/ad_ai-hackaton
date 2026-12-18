"""Описательная статистика одной серии без эталонной разметки."""
import csv

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.ndimage import label

from src.cli import paths
from src.data_io import REAL, read_stack, read_tiff
from src.visualize import binary


def measurements(frames, masks):
    if frames.ndim != 3 or not frames.size or frames.dtype != np.uint16:
        raise ValueError("Ожидается непустая серия uint16 (T, Y, X)")
    masks = binary(masks, frames.shape)
    rows = []
    previous = None
    for i, (frame, mask) in enumerate(zip(frames, masks)):
        # Диагональное касание соединяет пиксели тонкой линии.
        labels, count = label(mask, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(labels.ravel())[1:]  # исключаем фон
        area = int(mask.sum())
        rows.append(dict(
            frame=i, mean_intensity=float(frame.mean()), p99=float(np.percentile(frame, 99)),
            area_px=area, area_pct=100 * area / mask.size,
            delta_px=None if previous is None else area - previous,
            components=count, components_le10=int((sizes <= 10).sum()),
            pixels_le10=int(sizes[sizes <= 10].sum()),
        ))
        previous = area
    return rows


def plot(rows, path):
    fig = Figure(figsize=(11, 6.8), facecolor="white")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.085, right=.965, bottom=.16, top=.80, hspace=.58, wspace=.23)
    fig.text(.04, .93, "Реальная серия  /  Яркость и сегментация", size=19,
             weight="bold", color="#142D40")
    fig.text(.04, .88, "Каждая точка соответствует одному кадру. Ось X — номер кадра с нуля.",
             color="#495E6D", size=11)
    x = [r["frame"] for r in rows]
    panels = [
        ("mean_intensity", "Средняя яркость, отн. ед.", "#245C97", 1),
        ("area_pct", "Доля кадра под маской, %", "#00796E", 2),
        ("components", "Число связных областей", "#7352A0", 0),
        ("components_le10", "Из них площадью до 10 пикселей включительно", "#AC4A19", 0),
    ]
    for ax, (key, title, color, decimals) in zip(axes.flat, panels):
        ax.set_title(title, loc="left", size=11, weight="bold", pad=10, color="#142D40")
        ax.plot(x, [r[key] for r in rows], "o-", color=color, lw=1.8, ms=4)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE5EB")
        ax.tick_params(length=0, pad=6, colors="#495E6D")
        ax.margins(x=.025, y=.12)
        ax.set_xticks(sorted(set(range(0, len(x), 5)) | {x[-1]}))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=decimals == 0))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _, d=decimals: f"{v:.{d}f}".replace(".", ",")))
    fig.text(.04, .045, "Области связаны по 8 соседям. Их число не определяет число филаментов.",
             color="#495E6D", size=10)
    fig.savefig(path, dpi=160)


def analyze(data, predictions, output):
    rows = measurements(read_stack("real", data), read_tiff(predictions / REAL))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_frame.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, output / "dynamics.png")
    print(f"Обработано кадров: {len(rows)}. Результаты в {output}")


if __name__ == "__main__":
    args = paths("Анализ реальной серии", "data", "predictions")
    analyze(args.data, args.predictions, args.output)
