"""Общий разбор аргументов командной строки."""
import argparse
from pathlib import Path


def paths(description, *inputs):
    parser = argparse.ArgumentParser(description=description)
    for name in (*inputs, "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    return parser.parse_args()
