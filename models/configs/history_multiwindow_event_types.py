"""Агрегаты по event_type поверх multiwindow + pairwise 0.1; 1 млн / 10 эпох.

Контроль: neural-history-multiwindow-pairwise-a01-k16-1000k-10ep-s42.
User–item ветка не используется.
"""

TRAIN_CONFIG = {
    "loss_name": "candidate_bce_pairwise",
    "pairwise_alpha": 0.1,
    "pairwise_negatives": 16,
    "pairwise_seed": 1042,
    "data": "data/competition",
    "output": "runs/neural-history-multiwindow-event-types-a01-1m-10ep-s42",
    "device": "cuda",
    "train_feeds": 1000000,
    "val_feeds": 0,
    "chunk_feeds": 512,
    "batch_size": 128,
    "num_workers": 2,
    "prefetch_factor": 2,
    "pin_memory": True,
    "cuda_prefetch": True,
    "persistent_workers": True,
    "epochs": 10,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "width": 64,
    "layers": 2,
    "dropout": 0.1,
    "seed": 42,
    "threads": 8,
    "checkpoint_metric": "val_ndcg",
    "model_name": "history_multiwindow_event_types",
    "history_windows": [8, 32, 128, 256],
    "history_length": 256,
}
