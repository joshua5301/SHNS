import numpy as np
import torch
from scipy.sparse import csr_matrix
from src.dataset import Dataset

class Sampler:
    def __init__(self, dataset: Dataset, hyperparams: dict) -> None:
        self.dataset = dataset
        self.hyperparams = hyperparams
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.U = dataset.user_cnt
        self.I = dataset.item_cnt
        self.C = 2 ** hyperparams["cand_size_exp"]
        self.K = int(dataset.user_item_matrix.nnz)
        adj: csr_matrix = dataset.user_item_matrix.tocsr()
        indptr = adj.indptr.astype(np.int64)
        indices = adj.indices.astype(np.int64)

        users_edge = np.repeat(np.arange(self.U, dtype=np.int64), np.diff(indptr))
        pos_edge = indices.astype(np.int64)
        self.users_edge = torch.from_numpy(users_edge).long()
        self.pos_edge = torch.from_numpy(pos_edge).long()

        key_pos = users_edge * self.I + pos_edge
        self.key_pos_sorted = torch.from_numpy(np.sort(key_pos)).to(self.device)

    @torch.no_grad()
    def get_samples(self, batch_idx: torch.Tensor) -> torch.Tensor:
        batch_idx = batch_idx.detach().cpu()

        users = self.users_edge[batch_idx].to(self.device, non_blocking=True)
        pos = self.pos_edge[batch_idx].to(self.device, non_blocking=True)

        B = int(users.numel())
        neg = torch.randint(0, self.I, (B, self.C), device=self.device, dtype=torch.long)

        def get_conflict_mask(cur_neg: torch.Tensor):
            key = (users.unsqueeze(1) * self.I + cur_neg).reshape(-1)
            idx = torch.searchsorted(self.key_pos_sorted, key)
            idx = idx.clamp(0, self.key_pos_sorted.numel() - 1)
            hit = self.key_pos_sorted[idx] == key
            return hit.view(B, self.C)

        conflict = get_conflict_mask(neg)
        while conflict.any():
            neg[conflict] = torch.randint(0, self.I, (int(conflict.sum().item()),), device=self.device)
            conflict = get_conflict_mask(neg)
        return torch.cat([users.view(B, 1), pos.view(B, 1), neg], dim=1)
