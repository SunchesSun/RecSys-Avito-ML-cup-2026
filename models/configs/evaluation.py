"""Настройки локальной оценки: python -m evaluation.evaluate_neural_val."""

from pathlib import Path

from .selection import TRAIN_CONFIG

EVAL_CONFIG = {
    "data": "data/competition",
    "model": str(Path(TRAIN_CONFIG["output"]) / "model.pt"),
    "output": None,  # None — val_metrics.json рядом с моделью; существующий файл не перезаписывается.
    "device": TRAIN_CONFIG["device"],
    "batch_size": 64,
    "chunk_feeds": 256,
    "threads": 8,
}
