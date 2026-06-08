from __future__ import annotations

import torch
from torch import nn


class CharCNNRoleClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        numeric_dim: int,
        num_classes: int,
        char_emb_dim: int = 48,
        text_channels: int = 96,
        numeric_hidden: int = 64,
        fusion_hidden: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.numeric_dim = numeric_dim
        self.char_embedding = nn.Embedding(vocab_size, char_emb_dim, padding_idx=0)
        self.char_cnn = nn.Sequential(
            nn.Conv1d(char_emb_dim, text_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(text_channels, text_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        if numeric_dim > 0:
            self.numeric_mlp = nn.Sequential(
                nn.Linear(numeric_dim, numeric_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(numeric_hidden, numeric_hidden),
                nn.ReLU(),
            )
            fusion_dim = text_channels + numeric_hidden
        else:
            self.numeric_mlp = None
            fusion_dim = text_channels
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, char_ids: torch.Tensor, numeric: torch.Tensor | None = None) -> torch.Tensor:
        x = self.char_embedding(char_ids).transpose(1, 2)
        text_vec = self.char_cnn(x).squeeze(-1)
        if self.numeric_mlp is not None and numeric is not None and numeric.shape[1] > 0:
            numeric_vec = self.numeric_mlp(numeric)
            text_vec = torch.cat([text_vec, numeric_vec], dim=1)
        return self.classifier(text_vec)


