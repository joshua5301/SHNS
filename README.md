# SHNS

**Hard but Not Too Hard: Semi-Hard Negative Sampling for Implicit Collaborative Filtering**

This repository provides the official PyTorch implementation of SHNS ([CIKM 2026](https://dl.acm.org/doi/10.1145/3799682.3840570)).

## Environments
We used Python 3.14.4 with the following packages:

* torch==2.11.0
* numpy==2.4.4
* pandas==3.0.2
* scipy==1.17.1
* scikit-learn==1.8.0

## Training

### Amazon-Tools
```
python main.py --dataset tool --p 3.5 --T0 35 --cand_size_exp 12
```

### Amazon-Baby
```
python main.py --dataset baby --p 4.0 --T0 25 --cand_size_exp 12
```

### Amazon-Home
```
python main.py --dataset home --p 5.0 --T0 30 --cand_size_exp 12
```

### Epinions
```
python main.py --dataset epinions --p 2.0 --T0 245 --cand_size_exp 12
```