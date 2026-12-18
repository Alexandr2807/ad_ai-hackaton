"""Сохранить панели для записей из каталога предсказаний."""
from pathlib import Path

from src.cli import paths
from src.data_io import REAL, read_masks, read_stack, read_tiff
from src.visualize import binary, display_range, render, render_real


def visualize(data, predictions, output):
    files = sorted(predictions.glob("*.tif"))
    if not files:
        raise ValueError(f"Нет предсказаний TIFF в {predictions}")
    for path in files:
        rid = "real" if path.stem == Path(REAL).stem else path.stem
        frames = read_stack(rid, data)
        masks = binary(read_tiff(path), frames.shape)
        if rid == "real":
            mid = (len(frames) - 1) // 2
            limits = display_range(frames)
            overview = sorted({0, mid, len(frames) - 1})
            render_real(frames, masks, overview, output / "real_overview.png", limits)
            if len(frames) >= 3:
                render_real(frames, masks, range(mid - 1, mid + 2),
                            output / "real_neighbors.png", limits)
        else:
            truth = binary(read_masks(rid, data), frames.shape)
            i = min(14, len(frames) - 1)
            render(frames[i], masks[i], output / f"{rid}_{i}.png",
                   truth[i], record=rid, index=i)
        print(f"{rid} -> {output}")


if __name__ == "__main__":
    args = paths("Иллюстрации", "data", "predictions")
    visualize(args.data, args.predictions, args.output)
