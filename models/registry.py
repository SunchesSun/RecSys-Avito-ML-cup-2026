"""Model construction and checkpoint configuration, independent of training."""

from .baseline import Ranker
from .history import HistoryRanker
from .history_multiwindow import MultiWindowHistoryRanker, validate_windows
from .history_multiwindow_user_item import UserItemMultiWindowRanker
from .history_multiwindow_event_types import EventTypeMultiWindowRanker


# Add a model class and its constructor parameters here to extend the wrapper.
MODEL_REGISTRY = {
    "baseline": (Ranker, ("width", "layers", "dropout"), {}),
    "history_pool": (HistoryRanker, ("width", "layers", "dropout", "history_length"), {"attention": False}),
    "history_attention": (HistoryRanker, ("width", "layers", "dropout", "history_length"), {"attention": True}),
    "history_multiwindow": (MultiWindowHistoryRanker,
                            ("width", "layers", "dropout", "history_length", "history_windows"), {}),
    "history_multiwindow_user_item": (UserItemMultiWindowRanker,
                            ("width", "layers", "dropout", "history_length", "history_windows"), {}),
    "history_multiwindow_event_types": (EventTypeMultiWindowRanker,
                            ("width", "layers", "dropout", "history_length", "history_windows"), {}),
}


def model_spec(config):
    name = config.get("model_name", "baseline")
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_name {name!r}; choose from {list(MODEL_REGISTRY)}")
    _, parameters, _ = MODEL_REGISTRY[name]
    params = {key: config.get(key, 64) if key == "history_length" else config[key] for key in parameters}
    if params["width"] <= 0 or params["width"] % 4 or params["layers"] < 1:
        raise ValueError("width must be positive and divisible by 4; layers must be positive")
    if "history_length" in params and not 1 <= params["history_length"] <= 256:
        raise ValueError("history_length must be between 1 and 256")
    if "history_windows" in params:
        params["history_windows"] = list(validate_windows(params["history_windows"], params["history_length"]))
    return name, params


def build_model(category_count, config):
    name, params = model_spec(config)
    constructor, _, fixed = MODEL_REGISTRY[name]
    return constructor(category_count, **params, **fixed)


def history_length_for(config):
    return model_spec(config)[1].get("history_length", 0)


def checkpoint_config(checkpoint, defaults):
    # Old checkpoints must stay baseline even if TRAIN_CONFIG selects history.
    return {**defaults, **checkpoint.get("model_params", {}),
            "model_name": checkpoint.get("model_name", "baseline")}
