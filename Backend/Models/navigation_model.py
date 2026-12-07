from pathlib import Path

import torch
from torch import nn


CHECKPOINT_PATH = Path(__file__).with_name('navigation_checkpoint.pt')
CHECKPOINT_VERSION = 1
INFORMATION = 'responder'
CLARIFICATION = 'esclarecer'


class NavigationMLP(nn.Sequential):
    def __init__(self, embedding_size: int, hidden_size: int, class_count: int):
        super().__init__(
            nn.Linear(embedding_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_size, class_count),
        )


def encode_requests(encoder, requests: list[str]) -> torch.Tensor:
    embeddings = encoder.encode(
        requests, normalize_embeddings=True, show_progress_bar=False,
    )
    return torch.as_tensor(embeddings, dtype=torch.float32, device='cpu')
