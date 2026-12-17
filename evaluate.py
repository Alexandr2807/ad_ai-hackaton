"""Участник 3. Сравнить предсказания с масками по ID и индексу."""
from src.cli import paths


if __name__ == "__main__":
    args = paths("Оценка сегментации", "data", "predictions", "splits")
    raise SystemExit("TODO: добавить выбор группы и расчёт через src.metrics.score_record")
