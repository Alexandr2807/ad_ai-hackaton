"""Участник 4. Сохранить иллюстрации для отчёта."""
from src.cli import paths


if __name__ == "__main__":
    args = paths("Иллюстрации", "data", "predictions")
    raise SystemExit("TODO: реализовать выбор кадров и вызов src.visualize.render")
