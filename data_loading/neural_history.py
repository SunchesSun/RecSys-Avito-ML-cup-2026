"""Bounded history decoding; embeddings use the current split's memmap."""

import numpy as np
import torch
from torch.nn import functional as F


HISTORY_COLUMNS = ["history__item_id__embedding_idx", "history__category_id",
                   "history__event_type", "history__event_source"]


def prepare_history(chunk, mapping, items, length):
    """Return five CPU tensors [feeds, length, ...], newest events first.

    Padding and missing item embeddings are different: an event without an
    embedding still carries its category, type, source and recency.
    """
    columns = {name: chunk[name].list.slice(0, length).to_list() for name in HISTORY_COLUMNS}
    shape = (len(chunk), length)
    indices = np.full(shape, -1, dtype=np.int64)
    categories = np.zeros(shape, dtype=np.int64)
    types = np.zeros(shape, dtype=np.int64)
    sources = np.zeros(shape, dtype=np.int64)
    padding = np.ones(shape, dtype=bool)
    for row in range(len(chunk)):
        values = [columns[name][row] for name in HISTORY_COLUMNS]
        if any(value is None for value in values) or len({len(value) for value in values}) != 1:
            raise ValueError("History fields must be non-null lists with equal lengths")
        item_indices, category_ids, event_types, event_sources = values
        count = len(item_indices)
        indices[row, :count] = item_indices
        categories[row, :count] = [mapping.get(value, 0) for value in category_ids]
        types[row, :count] = event_types
        sources[row, :count] = event_sources
        padding[row, :count] = False
    if np.any(indices < -1) or np.any(indices >= len(items)):
        raise ValueError("History embedding index is outside the current split's table")
    if np.any((types < 0) | (types > 10)) or np.any((sources < 0) | (sources > 30)):
        raise ValueError("History event codes must follow the dataset vocabulary (types 0..10, sources 0..30)")
    available = (indices != -1) & ~padding
    # Do not read row zero once per missing/padded event.
    vectors = np.zeros((*shape, 128), dtype=np.float32)
    vectors[available] = items[indices[available]]
    features = torch.cat((F.normalize(torch.from_numpy(vectors), dim=-1),
                          torch.from_numpy(~available)[..., None]), dim=-1)
    return (features, torch.from_numpy(categories), torch.from_numpy(types),
            torch.from_numpy(sources), torch.from_numpy(padding))
