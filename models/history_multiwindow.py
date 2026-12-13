"""Candidate attention over history with separate recent/long-term summaries."""

import torch
from torch import nn

from .history import HistoryRanker


def validate_windows(windows, history_length):
    if not isinstance(windows, (list, tuple)) or not windows:
        raise ValueError("history_windows must be a non-empty list of event counts")
    if any(type(window) is not int or not 1 <= window <= history_length for window in windows):
        raise ValueError("Each history window must be an integer between 1 and history_length")
    if list(windows) != sorted(set(windows)):
        raise ValueError("history_windows must be unique and increasing")
    return tuple(windows)


class MultiWindowHistoryRanker(HistoryRanker):
    """Keep global candidate-to-history attention, concatenate prefix summaries.

    Each window contributes the same 128-vector + 5 scalars as HistoryRanker.
    The inherited forward uses the wider summary projection; attention and the
    candidate Transformer are otherwise unchanged.
    """

    def __init__(self, category_count, width=64, layers=2, dropout=0.1,
                 history_length=256, history_windows=(8, 32, 128, 256)):
        windows = validate_windows(history_windows, history_length)
        super().__init__(category_count, width, layers, dropout, history_length, attention=True)
        self.history_windows = windows
        self.history_features = nn.Linear(133 * len(windows), width)

    def summarize_history(self, features, category, history):
        return torch.cat([
            super(MultiWindowHistoryRanker, self).summarize_history(
                features, category, tuple(value[:, :window] for value in history)
            ) for window in self.history_windows
        ], dim=-1)
