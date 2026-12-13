"""Training objectives; validation keeps candidate-averaged BCE and ranking metrics."""

import math

import torch
from torch.nn import functional as F


LOSS_NAMES = ("candidate_bce", "feed_bce", "candidate_bce_pairwise")


def validate_loss_name(name):
    if name not in LOSS_NAMES:
        raise ValueError(f"Unknown loss_name {name!r}; choose from {LOSS_NAMES}")
    return name


def loss_config(config):
    """Resolve and validate loss settings before data scanning or model creation."""
    result = {"loss_name": validate_loss_name(config.get("loss_name", "candidate_bce"))}
    if result["loss_name"] == "candidate_bce_pairwise":
        alpha = config.get("pairwise_alpha", 0.1)
        negatives = config.get("pairwise_negatives", 16)
        seed = config.get("pairwise_seed", 1042)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
            raise ValueError("pairwise_alpha must be finite and nonnegative")
        if isinstance(negatives, bool) or not isinstance(negatives, int) or negatives < 1:
            raise ValueError("pairwise_negatives must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("pairwise_seed must be an integer in [0, 2**63)")
        result.update(pairwise_alpha=float(alpha), pairwise_negatives=negatives, pairwise_seed=seed)
    return result


def training_bce(logits, target, padding, candidate_count, loss_name):
    """Return objective, candidate BCE, and objective's epoch-aggregation weight.

    feed_bce gives equal weight to nonempty feeds, including all-negative feeds.
    Empty rows are ignored; an entirely padded batch has zero loss/gradients.
    No candidate expansion or GPU-to-CPU synchronization is needed.
    """
    validate_loss_name(loss_name)
    if loss_name == "candidate_bce_pairwise":
        raise ValueError("Compute the candidate BCE and sampled pairwise components separately")
    # Mask before BCE too, so even NaN/sentinel values in padding cannot affect gradients.
    losses = F.binary_cross_entropy_with_logits(
        logits.masked_fill(padding, 0), target.masked_fill(padding, 0), reduction="none"
    ).masked_fill(padding, 0)
    candidate_loss = losses.sum() / max(candidate_count, 1)
    if loss_name == "candidate_bce":
        return candidate_loss, candidate_loss, candidate_count
    lengths = (~padding).sum(dim=1)
    weight = (lengths > 0).sum()
    feed_means = losses.sum(dim=1) / lengths.clamp_min(1)
    loss = feed_means.sum() / weight.clamp_min(1)
    return loss, candidate_loss, weight


def sampled_pairwise_loss(logits, target, padding, negatives, generator):
    """Uniform negatives WITH replacement, independently for each positive/feed.

    Mean softplus(negative_logit - positive_logit) over K samples per positive,
    then over positives in each feed, then over all nonempty feeds. Feeds without
    pairs contribute zero but remain in the feed denominator. Dense O(B*N*K)
    sampling avoids CUDA nonzero synchronization and an O(B*N*N) pair matrix.
    The caller owns a separate device-local RNG; global/dropout RNG is untouched.
    """
    if isinstance(negatives, bool) or not isinstance(negatives, int) or negatives < 1:
        raise ValueError("negatives must be a positive integer")
    if generator is None:
        raise ValueError("A separate generator is required for pair sampling")
    batch, candidates = logits.shape
    safe_logits = logits.masked_fill(padding, 0)
    if candidates == 0:
        return safe_logits.sum(), padding.new_zeros((), dtype=torch.long)
    valid = ~padding
    positive = valid & (target == 1)
    negative = valid & (target == 0)
    negative_count = negative.sum(dim=1)
    # Each row starts with its negative indices; sentinel N fills the remainder.
    positions = torch.arange(candidates, device=logits.device).expand(batch, -1)
    negative_indices = positions.masked_fill(~negative, candidates).sort(dim=1).values
    random = torch.rand((batch, candidates, negatives), device=logits.device, generator=generator)
    ranks = (random * negative_count[:, None, None]).long()
    indices = negative_indices.gather(1, ranks.flatten(1)).clamp_max(candidates - 1)
    negative_scores = safe_logits.gather(1, indices).reshape(batch, candidates, negatives)
    has_pairs = positive & (negative_count[:, None] > 0)
    differences = (negative_scores - safe_logits[:, :, None]).masked_fill(~has_pairs[:, :, None], 0)
    per_positive = F.softplus(differences).mean(dim=2).masked_fill(~has_pairs, 0)
    per_feed = per_positive.sum(dim=1) / positive.sum(dim=1).clamp_min(1)
    feed_count = valid.any(dim=1).sum()
    return per_feed.sum() / feed_count.clamp_min(1), feed_count
