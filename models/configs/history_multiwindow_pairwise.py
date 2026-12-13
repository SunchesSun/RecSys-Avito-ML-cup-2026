"""Candidate BCE + 0.1 * pairwise; контрольный бюджет 700k / 7 эпох."""

TRAIN_CONFIG = {
    "loss_name": "candidate_bce_pairwise",
    "pairwise_alpha": 0.1,
    "pairwise_negatives": 16,  # На позитив, равномерно с возвращением внутри ленты.
    "pairwise_seed": 1042,  # Отдельный генератор; не влияет на RNG dropout.
    "data": "data/competition",
    "output": "runs/neural-history-multiwindow-pairwise-a01-k16-1000k-10ep-s43",
    "device": "cuda",
    "train_feeds": 1_000_000,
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
    "seed": 43,
    "threads": 8,
    "checkpoint_metric": "val_ndcg",
    "model_name": "history_multiwindow",
    "history_windows": [8, 32, 128, 256],
    "history_length": 256,
}
