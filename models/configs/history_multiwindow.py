"""Окна истории 8/32/128/256. Основан на lightning.py для запуска attention-04."""

# Пути относительно рабочей папки; CLI-флаги переопределяют эти значения.
TRAIN_CONFIG = {
    "data": "data/competition",
    "output": "runs/neural-history-multiwindow-02",  # Для нового запуска укажите новую папку.
    "device": "cuda",
    "train_feeds": 0,  # 0 — весь train.
    "val_feeds": 0,  # 0 — весь val.
    "chunk_feeds": 512,  # Число лент в порции, загружаемой с диска в RAM.
    "batch_size": 128,  
    "num_workers": 2,
    "prefetch_factor": 2,  # Число батчей, подготавливаемых заранее каждым worker.
    "pin_memory": True,  # Закреплённая RAM для быстрой передачи батчей на CUDA.
    "cuda_prefetch": True,  # Передавать следующий батч на GPU в отдельном CUDA stream.
    "persistent_workers": True,  # Не перезапускать загрузчики между эпохами.
    "epochs": 10,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "width": 64,  # Должна делиться на 4 (число attention-голов).
    "layers": 2,
    "dropout": 0.1,
    "seed": 42,
    "threads": 8,
    "checkpoint_metric": "val_ndcg",  # Или val_ndcg / val_ndcg_at_10 / val_ndcg_at_30.
    "model_name": "history_multiwindow",
    "history_windows": [8, 32, 128, 256],  # Вложенные окна от самых новых событий.
    "history_length": 256,  # Последние 1..256 событий; baseline историю не читает.
}