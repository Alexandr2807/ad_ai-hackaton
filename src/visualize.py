"""Участник 4. Подготовить панели для отчёта."""
from pathlib import Path
import numpy as np


def render(frame: np.ndarray, prediction: np.ndarray, output: Path,
           truth: np.ndarray | None = None) -> None:
    """Без truth показать только исходный кадр и наложение."""
    raise NotImplementedError("Добавьте визуализацию и легенду")
