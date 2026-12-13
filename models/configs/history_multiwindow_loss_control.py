"""Контроль для сравнения loss: текущий candidate BCE, 700 тыс. лент, 7 эпох.

Параметры зафиксированы отдельно от history_multiwindow.py, чтобы последующие
правки основного конфига не меняли условия этого эксперимента.
Loss выбирается ключом loss_name; здесь сохранено исходное усреднение по кандидатам.
"""

TRAIN_CONFIG = {
    "loss_name": "candidate_bce",
    "data": "data/competition",
    "output": "runs/neural-history-multiwindow-bce-control",
    "device": "cuda",
    "train_feeds": 700_000,
    "val_feeds": 0,  # Полный val во всех сравниваемых запусках.
    "chunk_feeds": 512,
    "batch_size": 128,
    "num_workers": 2,
    "prefetch_factor": 2,
    "pin_memory": True,
    "cuda_prefetch": True,
    "persistent_workers": True,
    "epochs": 7,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "width": 64,
    "layers": 2,
    "dropout": 0.1,
    "seed": 42,
    "threads": 8,
    "checkpoint_metric": "val_ndcg",
    "model_name": "history_multiwindow",
    "history_windows": [8, 32, 128, 256],
    "history_length": 256,
}
