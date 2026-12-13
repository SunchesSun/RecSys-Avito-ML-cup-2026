"""Original candidate-set Transformer architecture."""

import torch
from torch import nn
from torch.nn import functional as F


class Ranker(nn.Module):
    def __init__(self, category_count, width=64, layers=2, dropout=0.1):
        super().__init__()
        self.category = nn.Embedding(category_count + 1, 8, padding_idx=0)
        self.candidate = nn.Linear(142, width)
        self.user = nn.Linear(128, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=2 * width, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.score = nn.Linear(width, 1)

    def forward(
        self, features: torch.Tensor, category: torch.Tensor, users: torch.Tensor, padding: torch.Tensor
    ) -> torch.Tensor:
        """Float32 features [B,N,134], users [B,128]; int64 category [B,N];
        bool padding [B,N] (True=pad). Return float32 logits [B,N].
        """
        candidates = self.candidate(torch.cat((features, self.category(category)), dim=-1))
        tokens = torch.cat((self.user(users)[:, None, :], candidates), dim=1)
        mask = F.pad(padding, (1, 0), value=False)
        context = self.encoder(tokens, src_key_padding_mask=mask)
        return self.score(context[:, 1:]).squeeze(-1)
