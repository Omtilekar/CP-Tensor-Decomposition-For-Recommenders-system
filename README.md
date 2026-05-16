# CP Tensor Decomposition for Recommender Systems

**MATH 612 — Computational Methods for Equation Solving and Function Minimization**  
University of Delaware · Prof. Jingmei Qiu · Spring 2026  
**Student:** Om Tilekar

---

## Overview

This project models the MovieLens 100K collaborative-filtering task as a **CP (CANDECOMP/PARAFAC) tensor decomposition** over a 943 × 1,682 × 10 sparse tensor (sparsity 99.37%). Three optimisation algorithms are implemented from scratch and benchmarked:

| Solver | Best Test RMSE | Iterations | Wall Time |
|--------|---------------|------------|-----------|
| ALS | 1.0024 | 30 | 32 s |
| Gradient Descent | 0.9519 ★ | 6,850 | 246 s |
| **L-BFGS** | **0.9992** | **24** | **7 s** ★ |

## Structure

```
CP-Tensor-Decomposition/
├── CP_Decomposition.ipynb   # Main notebook (all code + outputs)
├── data/
│   ├── raw/                 # MovieLens 100K (u.data, u.item)
│   └── processed/           # train.csv, test.csv (80/20 split)
├── plots/                   # All generated figures
├── ppt/                     # Presentation slides
└── report/
    ├── report.tex           # LaTeX source
    └── report.pdf           # Compiled report (10 pages)
```

## Methods

### Tensor Formulation
User ratings are encoded as a 3-way tensor **X** ∈ ℝ^(943×1682×10), where the third mode is 10 equal-width time bins. The CP decomposition approximates:

> **X** ≈ Σ_r **a**_r ⊗ **b**_r ⊗ **c**_r

Solved by minimising the regularised squared loss over observed entries Ω:

> min_{A,B,C} Σ_{(i,j,k)∈Ω} (x_ijk − a_i^T (b_j ⊙ c_k))² + λ(‖A‖² + ‖B‖² + ‖C‖²)

### Solvers
- **ALS** — Alternating Least Squares: exact ridge sub-problems via `np.linalg.solve`, monotone convergence guaranteed, O(|Ω|R²) per sweep.
- **GD** — Full-batch Gradient Descent with adaptive learning-rate decay and patience-based early stopping.
- **L-BFGS** — Quasi-Newton with automatic Wolfe-condition line search via `scipy.optimize.minimize`.

## Key Results

- **L-BFGS** is 4× faster than ALS and 35× faster than GD to reach competitive accuracy.
- **GD** achieves the lowest RMSE (0.9519) after 6,850 iterations.
- **ALS runtime scales linearly** with |Ω|, confirmed by a log-log scaling experiment.
- Optimal hyperparameters: rank R = 5, λ = 1.0 (ALS) / λ = 1e-4 (GD, L-BFGS).

## Dataset

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) — 100,000 ratings from 943 users on 1,682 movies (1994–1998).

## Requirements

```
numpy pandas matplotlib scikit-learn scipy
```
