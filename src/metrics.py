"""Участник 3. Суммировать TP, FP и FN по всем кадрам записи."""
import numpy as np


def score_record(predicted: np.ndarray, truth: np.ndarray) -> dict:
    """Два bool-стека (T, Y, X) → dice, iou, precision, recall."""
    raise NotImplementedError("Добавьте проверку формы и расчёт метрик")
