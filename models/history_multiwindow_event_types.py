"""Multiwindow history plus candidate-conditioned summaries per event type."""

import torch
from torch import nn
from torch.nn import functional as F

from .history_multiwindow import MultiWindowHistoryRanker


class EventTypeMultiWindowRanker(MultiWindowHistoryRanker):
    """Four scalars for each code 0..10 over the full truncated history.

    Order per type: cosine to mean embedding, candidate-category share,
    log1p(event count), embedding coverage. Real type-0 events are distinct
    from padding. Anonymous codes are not assigned behavioral meanings.
    """

    EVENT_TYPES = 11
    FEATURES_PER_TYPE = 4

    def __init__(self, category_count, width=64, layers=2, dropout=0.1,
                 history_length=256, history_windows=(8, 32, 128, 256)):
        super().__init__(category_count, width, layers, dropout, history_length, history_windows)
        # Preserve parent initialization and its RNG state; start with identical logits.
        self.event_summary_weight = nn.Parameter(torch.zeros(width, self.EVENT_TYPES * self.FEATURES_PER_TYPE))

    def event_type_features(self, features, category, history):
        vectors, categories, event_types, _, padding = history
        valid = ~padding
        types = event_types.masked_fill(padding, 0)
        membership = F.one_hot(types, num_classes=self.EVENT_TYPES).to(features.dtype)
        membership = membership.masked_fill(padding[..., None], 0)  # [B,H,T]
        counts = membership.sum(dim=1)  # [B,T]
        available = valid & (vectors[..., 128] == 0)
        available_membership = membership * available[..., None]
        available_counts = available_membership.sum(dim=1)
        items = vectors[..., :128].masked_fill(~available[..., None], 0)
        means = torch.bmm(available_membership.transpose(1, 2), items)
        means = means / available_counts.clamp_min(1)[..., None]

        # A missing candidate embedding cannot contribute to cosine.
        candidates = features[..., 5:133].masked_fill((features[..., 133] != 0)[..., None], 0)
        cosine = torch.bmm(F.normalize(candidates, dim=-1), F.normalize(means, dim=-1).transpose(1, 2))
        matches = ((category[:, :, None] == categories[:, None, :]) &
                   (category[:, :, None] != 0) & valid[:, None, :])
        shares = torch.bmm(matches.to(features.dtype), membership) / counts.clamp_min(1)[:, None, :]
        lengths = torch.log1p(counts)[:, None, :].expand_as(cosine)
        coverage = (available_counts / counts.clamp_min(1))[:, None, :].expand_as(cosine)
        return torch.stack((cosine, shares, lengths, coverage), dim=-1).flatten(start_dim=2)

    def history_summary_tokens(self, features, category, history):
        original = super().history_summary_tokens(features, category, history)
        return original + F.linear(self.event_type_features(features, category, history), self.event_summary_weight)
