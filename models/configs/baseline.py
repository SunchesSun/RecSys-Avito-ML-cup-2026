"""Settings for the original baseline: python -m baselines.neural_baseline."""

TRAIN_CONFIG = {
    "train_feeds": 1_000_000,
    "val_feeds": 10_000,
    "epochs": 5,
    "batch_size": 64,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "width": 64,
    "layers": 2,
    "dropout": 0.1,
    "seed": 42,
    "threads": 8,
}
