import random
import numpy as np
import torch
from src.dataset import Dataset
from src.utils import get_dataset, get_hyperparams
from src.trainer import Trainer
from src.model import Model
from src.sampler import Sampler

if __name__ == '__main__':
    hyperparams = get_hyperparams()
    print(f'hyperparams: {hyperparams}')

    seed = hyperparams['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dataset = get_dataset(hyperparams['dataset'])
    trainer = Trainer(dataset)
    sampler = Sampler(dataset, hyperparams)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Model(dataset, hyperparams).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hyperparams['lr'])

    best_val_result = None
    best_test_result = None
    best_recall = -1e10
    patience = 10

    for epoch in range(1000):
        hyperparams['epoch'] = epoch
        trainer.train_model(model, optimizer, sampler, hyperparams)
        val_result = trainer.validate(model)
        test_result = trainer.test(model)

        cur_recall = val_result['recall_20']
        print(cur_recall)

        if cur_recall > best_recall:
            best_recall = cur_recall
            best_val_result = val_result
            best_test_result = test_result
            patience = 10
        else:
            patience -= 1
            if patience == 0:
                break
    print(best_test_result)
