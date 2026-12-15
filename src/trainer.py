import torch
from src.dataset import Dataset
from src.model import Model
from src.sampler import Sampler
from src.utils import get_recall, get_ndcg

def get_bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.log(1 + torch.exp(neg_scores - pos_scores)))

def get_reg_loss(user_embs: torch.Tensor, pos_embs: torch.Tensor, neg_embs: torch.Tensor) -> torch.Tensor:
    reg_loss = (torch.norm(user_embs) ** 2 + torch.norm(pos_embs) ** 2 + torch.norm(neg_embs) ** 2) / 2
    reg_loss /= len(user_embs)
    return reg_loss

class Trainer:
    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        valid_trues = self.dataset.val_df.groupby('user_id')['item_id'].apply(list).to_dict()
        self.valid_trues = [valid_trues[i] if i in valid_trues else [] for i in range(self.dataset.user_cnt)]
        test_trues = self.dataset.test_df.groupby('user_id')['item_id'].apply(list).to_dict()
        self.test_trues = [test_trues[i] if i in test_trues else [] for i in range(self.dataset.user_cnt)]

    def get_shns_loss(self, model: Model, users: torch.Tensor, pos: torch.Tensor, neg_cand: torch.Tensor) -> torch.Tensor:
        B, C = neg_cand.size()
        def stochastic_round(x: torch.Tensor) -> torch.Tensor:
            lower = torch.floor(x)
            prob_up = x - lower
            rand = torch.rand_like(x)
            rounded = torch.where(rand < prob_up, lower + 1, lower)
            return rounded.to(torch.long)

        user_embeddings, item_embeddings = model.get_embeddings()
        user_neg = user_embeddings[users].unsqueeze(1) * item_embeddings[neg_cand]
        user_neg = torch.sum(user_neg, dim=-1)

        alpha = self.hyperparams['K'] / self.dataset.item_cnt + (self.hyperparams['epoch'] / self.hyperparams['T0']) ** self.hyperparams['p']
        alpha = min(alpha, 1)

        neg_rank = alpha * (C - 1)
        neg_rank = torch.full((B,), neg_rank, dtype=torch.float32)
        neg_rank = torch.clamp(neg_rank, min=0, max=(C - 1))
        neg_rank = stochastic_round(neg_rank)

        neg_cand_indices = torch.argsort(user_neg, dim=1, descending=True)[torch.arange(B), neg_rank]
        neg = neg_cand[torch.arange(B), neg_cand_indices].detach()

        pos_embeddings = item_embeddings[pos]
        neg_embeddings = item_embeddings[neg]
        pos_scores = torch.sum(user_embeddings[users] * pos_embeddings, dim=1)
        neg_scores = torch.sum(user_embeddings[users] * neg_embeddings, dim=1)
        loss = get_bpr_loss(pos_scores, neg_scores)
        reg_loss = get_reg_loss(model.user_embeddings(users), model.item_embeddings(pos), model.item_embeddings(neg))
        loss += reg_loss * self.hyperparams['reg']
        return loss

    def train_model(self, model: Model, optimizer: torch.optim.Optimizer, sampler: Sampler, hyperparams: dict) -> Model:
        self.hyperparams = hyperparams
        model = model.to(self.device)
        idx_loader = torch.utils.data.DataLoader(
            torch.arange(sampler.K),
            batch_size=hyperparams["batch_size"],
            shuffle=True,
            num_workers=4,
        )
        for (step, batch_idx) in enumerate(idx_loader):
            cur_batch = sampler.get_samples(batch_idx)
            optimizer.zero_grad()
            users = cur_batch[:, 0]
            pos = cur_batch[:, 1]
            neg_cand = cur_batch[:, 2:]
            loss = self.get_shns_loss(model, users, pos, neg_cand)
            loss.backward()
            optimizer.step()
        return model

    def validate(self, model: Model) -> tuple:
        result = {}
        for topk in [20, 50]:
            model.eval()
            with torch.no_grad():
                preds = model.get_topk(topk).to('cpu').numpy().tolist()
            model.train()

            cur_recall = get_recall(preds, self.valid_trues)
            cur_ndcg = get_ndcg(preds, self.valid_trues)
            result[f'recall_{topk}'] = cur_recall
            result[f'ndcg_{topk}'] = cur_ndcg
        return result

    def test(self, model: Model) -> tuple:
        result = {}
        for topk in [20, 50]:
            model.eval()
            with torch.no_grad():
                preds = model.get_topk(topk).to('cpu').numpy().tolist()
            model.train()

            cur_recall = get_recall(preds, self.test_trues)
            cur_ndcg = get_ndcg(preds, self.test_trues)
            result[f'recall_{topk}'] = cur_recall
            result[f'ndcg_{topk}'] = cur_ndcg
        return result