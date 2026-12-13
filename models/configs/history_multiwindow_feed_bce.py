"""BCE с равным весом лент: сравнение с loss_control, 700 тыс. лент, 7 эпох.

Зафиксированная копия параметров контроля; меняются только loss_name и output.
"""

TRAIN_CONFIG = {
    "loss_name": "feed_bce",
    "data": "data/competition",
    "output": "runs/neural-history-multiwindow-feed-bce-700k-7ep-s42",
    "device": "cuda",
    "train_feeds": 700_000,
    "val_feeds": 0,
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
