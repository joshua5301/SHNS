import torch
import numpy as np
import pandas as pd
from src.dataset import Dataset

class Model(torch.nn.Module):
    def __init__(self, dataset: Dataset, hyperparams: dict) -> None:
        super(Model, self).__init__()
        self.dataset = dataset
        self.hyperparams = hyperparams
        self.user_embeddings = torch.nn.Embedding(
            self.dataset.user_cnt, self.hyperparams['emb_size']
        )
        self.item_embeddings = torch.nn.Embedding(
            self.dataset.item_cnt, self.hyperparams['emb_size']
        )
        torch.nn.init.xavier_uniform_(self.user_embeddings.weight)
        torch.nn.init.xavier_uniform_(self.item_embeddings.weight)

    def forward(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        user_embeddings, item_embeddings = self.get_embeddings()
        user_embeddings = user_embeddings[user_indices]
        item_embeddings = item_embeddings[item_indices]
        return torch.sum(user_embeddings * item_embeddings, dim=1)

    def get_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.user_embeddings.weight, self.item_embeddings.weight

    def get_topk(self, k: int, batch_size: int = 1000) -> torch.Tensor:
        user_embeddings, item_embeddings = self.get_embeddings()
        csr = self.dataset.user_item_matrix.tocsr()

        topks = []
        for start in range(0, self.dataset.user_cnt, batch_size):
            end = min(start + batch_size, self.dataset.user_cnt)
            scores = user_embeddings[start:end] @ item_embeddings.T
            sub = csr[start:end]
            rows = np.repeat(np.arange(end - start), np.diff(sub.indptr))
            cols = sub.indices
            scores[rows, cols] = -torch.inf
            topks.append(scores.topk(k, dim=1).indices)
        return torch.cat(topks)
