"""Candidate Transformer with pooled or candidate-conditioned history."""

import torch
from torch import nn
from torch.nn import functional as F

from .baseline import Ranker


class HistoryRanker(Ranker):
    """Baseline candidate Transformer augmented with recent user events.

    Candidate-conditioned dot-product attention is inspired by interest models;
    this is not a reproduction of DIN's local activation network.
    """

    def __init__(self, category_count, width=64, layers=2, dropout=0.1,
                 history_length=64, attention=True):
        super().__init__(category_count, width, layers, dropout)
        self.event_type = nn.Embedding(11, 8, padding_idx=0)
        self.event_source = nn.Embedding(31, 8, padding_idx=0)
        self.recency = nn.Embedding(history_length, 8)
        self.history_projection = nn.Sequential(nn.Linear(129 + 8 * 4, width), nn.GELU())
        # Mean item vector + category share, mean/max similarity, length,
        # and fraction of events with an available item embedding.
        self.history_features = nn.Linear(128 + 5, width)
        self.history_context = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False) if attention else None
        self.key = nn.Linear(width, width, bias=False) if attention else None

    def summarize_history(self, features, category, history):
        vectors, categories, _, _, padding = history
        valid = ~padding
        available = valid & (vectors[..., 128] == 0)
        item_vectors = vectors[..., :128].masked_fill(~available[..., None], 0)
        count = valid.sum(-1, keepdim=True)
        available_count = available.sum(-1, keepdim=True)
        mean = item_vectors.sum(1) / available_count.clamp_min(1)
        candidates = features[..., 5:133]
        similarities = torch.bmm(candidates, item_vectors.transpose(1, 2))
        max_similarity = similarities.masked_fill(~available[:, None, :], -torch.inf).amax(-1)
        max_similarity = torch.where(available_count > 0, max_similarity, 0)
        mean_similarity = torch.bmm(candidates, F.normalize(mean, dim=-1).unsqueeze(-1)).squeeze(-1)
        matches = ((category[:, :, None] == categories[:, None, :])
                   & (category[:, :, None] != 0) & valid[:, None, :])
        share = matches.sum(-1) / count.clamp_min(1)
        length = torch.log1p(count.float()).expand_as(share)
        coverage = (available_count / count.clamp_min(1)).expand_as(share)
        scalars = torch.stack((share, mean_similarity, max_similarity, length, coverage), dim=-1)
        return torch.cat((mean[:, None, :].expand(-1, features.shape[1], -1), scalars), dim=-1)

    def candidate_tokens(self, features, category, users, padding):
        """Build candidate tokens; subclasses may add explicit interactions."""
        return self.candidate(torch.cat((features, self.category(category)), dim=-1))

    def history_summary_tokens(self, features, category, history):
        """Project summary features; subclasses may add independent summaries."""
        return self.history_features(self.summarize_history(features, category, history))

    def forward(self, features, category, users, padding, history):
        vectors, categories, event_types, sources, history_padding = history
        # Mask first: arbitrary padded values must not affect summaries or logits.
        vectors = vectors.masked_fill(history_padding[..., None], 0)
        categories = categories.masked_fill(history_padding, 0)
        event_types = event_types.masked_fill(history_padding, 0)
        sources = sources.masked_fill(history_padding, 0)
        history = (vectors, categories, event_types, sources, history_padding)
        candidates = self.candidate_tokens(features, category, users, padding)
        candidates = candidates + self.history_summary_tokens(features, category, history)
        positions = torch.arange(vectors.shape[1], device=vectors.device)
        events = self.history_projection(torch.cat((
            vectors, self.category(categories), self.event_type(event_types), self.event_source(sources),
            self.recency(positions)[None].expand(vectors.shape[0], -1, -1),
        ), dim=-1)).masked_fill(history_padding[..., None], 0)
        if self.query is None:
            context = events.sum(1) / (~history_padding).sum(-1, keepdim=True).clamp_min(1)
            context = context[:, None, :]
        else:
            scores = torch.bmm(self.query(candidates), self.key(events).transpose(1, 2)) / events.shape[-1] ** 0.5
            # Fully empty histories yield zero context, never softmax(-inf, ...).
            weights = scores.masked_fill(history_padding[:, None, :], torch.finfo(scores.dtype).min).softmax(-1)
            weights = weights.masked_fill(history_padding[:, None, :], 0)
            context = torch.bmm(weights, events)
        candidates = candidates + self.history_context(context)
        tokens = torch.cat((self.user(users)[:, None, :], candidates), dim=1)
        context = self.encoder(tokens, src_key_padding_mask=F.pad(padding, (1, 0), value=False))
        return self.score(context[:, 1:]).squeeze(-1)
