"""CatBoost data, model and fit settings."""

# Snapshot of src/train_ranker/defaults.py, with local experiment settings.
MODEL_PARAMS = {
    "boosting_type": "Plain",
    "max_ctr_complexity": 1,
    "objective": "YetiRank",
    "task_type": "CPU",
    "eval_metric": "NDCG:top=30;type=Base",
    "early_stopping_rounds": 100,
    "gpu_ram_part": 0.8,
    "learning_rate": 0.4,
    "num_trees": 2000,
    "random_state": 666,
    "l2_leaf_reg": 5,
    "nan_mode": "Min",
    "allow_writing_files": False,
    "thread_count": 8,
    "devices": "0",
}

FIT_PARAMS = {"verbose": 100, "use_best_model": True, "early_stopping_rounds": 50}

DATA_PARAMS = {"train_feeds": 1_000_000, "val_feeds": 10_000}
