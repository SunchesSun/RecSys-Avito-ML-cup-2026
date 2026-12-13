"""Multiwindow history with explicit user-item cosine and availability features."""

import torch
from torch import nn
from torch.nn import functional as F

from .history_multiwindow import MultiWindowHistoryRanker


class UserItemMultiWindowRanker(MultiWindowHistoryRanker):
    """Add two scalars to candidate tokens before history attention/Transformer.

    Raw embedding-space alignment is a hypothesis, not an assumption about the
    dataset. The zero-initialized projection lets training learn its usefulness.
    """

    def __init__(self, category_count, width=64, layers=2, dropout=0.1,
                 history_length=256, history_windows=(8, 32, 128, 256)):
        super().__init__(category_count, width, layers, dropout, history_length, history_windows)
        # No random initialization: shared weights and RNG match the parent model.
        self.user_item_weight = nn.Parameter(torch.zeros(width, 2))

    def user_item_features(self, features, users, padding):
        # Input layout: f1..f5, normalized item vector[128], item-missing flag.
        item_valid = (~padding) & (features[..., 133] == 0)
        items = features[..., 5:133].masked_fill(~item_valid[..., None], 0)
        user_valid = users.square().sum(dim=-1) > 0
        available = item_valid & (items.square().sum(dim=-1) > 0) & user_valid[:, None]
        cosine = F.cosine_similarity(users[:, None, :], items, dim=-1)
        cosine = cosine.masked_fill(~available, 0)
        return torch.stack((cosine, available.to(cosine.dtype)), dim=-1)

    def candidate_tokens(self, features, category, users, padding):
        candidates = super().candidate_tokens(features, category, users, padding)
        interactions = self.user_item_features(features, users, padding)
        return candidates + F.linear(interactions, self.user_item_weight)
