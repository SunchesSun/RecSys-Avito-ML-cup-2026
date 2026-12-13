"""Streaming binary NDCG, matching calculate_metrics.py and CatBoost conventions."""

import numpy as np

NDCG_CUTOFFS = {"ndcg": None, "ndcg_at_10": 10, "ndcg_at_30": 30}
METRIC_DEFINITION = "binary_gain_log2_discount_pessimistic_ties_equal_feed_weight_empty_is_one"


class StreamingRankingMetrics:
    """Accumulate sums and counts only; each row of a batch is one complete feed."""

    def __init__(self):
        self.sums = dict.fromkeys(NDCG_CUTOFFS, 0.0)
        self.groups = self.rows = self.positives = self.empty_groups = 0

    def update(self, scores, targets, padding):
        scores = np.asarray(scores, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        padding = np.asarray(padding, dtype=bool)
        if scores.ndim != 2 or scores.shape != targets.shape or scores.shape != padding.shape:
            raise ValueError("scores, targets and padding must have the same [feeds, candidates] shape")
        if not scores.size or np.any((~padding).sum(axis=1) == 0):
            raise ValueError("Each feed must contain at least one candidate")
        if not np.isfinite(scores[~padding]).all() or not np.isin(targets[~padding], [0, 1]).all():
            raise ValueError("Scores must be finite and targets must be binary")
        labels = np.where(padding, 0.0, targets)
        safe_scores = np.where(padding, -np.inf, scores)
        # For tied scores, negatives precede positives (pessimistic ties).
        order = np.lexsort((labels, -safe_scores), axis=1)
        ranked = np.take_along_axis(labels, order, axis=1)
        ideal = np.sort(labels, axis=1)[:, ::-1]
        discounts = 1.0 / np.log2(np.arange(scores.shape[1]) + 2.0)
        dcg = np.cumsum(ranked * discounts, axis=1)
        idcg = np.cumsum(ideal * discounts, axis=1)
        for name, cutoff in NDCG_CUTOFFS.items():
            last = scores.shape[1] - 1 if cutoff is None else min(cutoff, scores.shape[1]) - 1
            values = np.divide(dcg[:, last], idcg[:, last], out=np.ones(scores.shape[0]),
                               where=idcg[:, last] > 0)
            self.sums[name] += float(values.sum())
        self.groups += scores.shape[0]
        self.rows += int((~padding).sum())
        self.positives += int(labels.sum())
        self.empty_groups += int((labels.sum(axis=1) == 0).sum())

    def compute(self):
        if not self.groups:
            raise ValueError("No feeds have been evaluated")
        return {"rows": self.rows, "groups": self.groups, "positives": self.positives,
                **{name: total / self.groups for name, total in self.sums.items()},
                "groups_without_positives": self.empty_groups}
