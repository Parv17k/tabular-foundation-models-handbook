# %% [markdown]
# # 03 · Build a tiny Prior-Data Fitted Network (PFN) from scratch
#
# This is the whole TabPFN idea in ~150 lines of PyTorch:
#
# 1. **Prior:** a recipe that generates random classification *tasks*.
# 2. **Training:** show the transformer a task's labelled rows (the context)
#    plus unlabelled query rows, and train it to predict the query labels.
#    The loss is ordinary cross-entropy.
# 3. **Inference:** give it a *new* dataset as context. No gradient steps;
#    prediction is one forward pass. That is in-context learning.
#
# Müller et al. (ICLR 2022, arXiv:2112.10510) show that minimizing this loss
# over tasks drawn from the prior trains the network to approximate the
# **posterior predictive distribution** under that prior.
#
# The design is deliberately simple (row-level tokens, like TabPFN v1). For a
# faithful, readable re-implementation of the TabPFN v2 architecture, see
# nanoTabPFN (Pfefferle et al., 2025, arXiv:2511.03634).
#
# Runtime: about 2-4 minutes on a laptop CPU with the defaults below.

# %%
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_FEATURES = 5          # fixed feature count keeps the demo simple
N_CLASSES = 2

# %% [markdown]
# ## 1. The prior: random tasks from random small neural networks
# Each task samples a random 1-hidden-layer MLP with a random activation, then
# labels points by thresholding its output at the median, so classes are
# balanced. Real PFN priors (TabPFN v2) use structural causal models with many
# more mechanisms: trees, discretization, noise, missingness, warping.

# %%
ACTS = [torch.tanh, torch.relu, torch.sin, lambda z: z]


def sample_task(batch: int, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return X: (batch, n_rows, F) and y: (batch, n_rows) in {0, 1}."""
    X = torch.randn(batch, n_rows, N_FEATURES)
    # randomly make some features irrelevant (teaches robustness to noise cols)
    keep = (torch.rand(batch, 1, N_FEATURES) > 0.3).float()
    hidden = 16
    W1 = torch.randn(batch, N_FEATURES, hidden) / math.sqrt(N_FEATURES)
    W2 = torch.randn(batch, hidden, 1) / math.sqrt(hidden)
    act = ACTS[np.random.randint(len(ACTS))]
    logits = (act((X * keep) @ W1) @ W2).squeeze(-1)
    logits = logits + 0.1 * torch.randn_like(logits)            # label noise
    y = (logits > logits.median(dim=1, keepdim=True).values).long()
    return X, y


# %% [markdown]
# ## 2. The model
# Each row becomes one token: `embed(x) + embed(y)` for context rows and
# `embed(x)` alone for query rows. An attention mask lets **every token attend
# only to context tokens**. Query rows can't see each other, so each
# prediction depends only on the training set. TabPFN uses the same rule.

# %%
class TinyPFN(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=4):
        super().__init__()
        self.x_enc = nn.Linear(N_FEATURES, d_model)
        self.y_enc = nn.Embedding(N_CLASSES, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, N_CLASSES))

    def forward(self, X_ctx, y_ctx, X_qry):
        n_ctx, n_qry = X_ctx.shape[1], X_qry.shape[1]
        ctx = self.x_enc(X_ctx) + self.y_enc(y_ctx)
        qry = self.x_enc(X_qry)
        tokens = torch.cat([ctx, qry], dim=1)
        L = n_ctx + n_qry
        # True = "may NOT attend". Block attention to every query column.
        mask = torch.zeros(L, L, dtype=torch.bool, device=tokens.device)
        mask[:, n_ctx:] = True
        h = self.encoder(tokens, mask=mask)
        return self.head(h[:, n_ctx:])        # logits for query rows


# %% [markdown]
# ## 3. Pretraining on synthetic tasks only
# We vary the context size so the model learns to use small and large
# contexts. No real data is used anywhere in training.

# %%
model = TinyPFN().to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
STEPS, BATCH = 1500, 32
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS)

t0 = time.time()
model.train()
for step in range(1, STEPS + 1):
    n_ctx = np.random.randint(20, 200)
    X, y = sample_task(BATCH, n_ctx + 50)
    X, y = X.to(DEVICE), y.to(DEVICE)
    logits = model(X[:, :n_ctx], y[:, :n_ctx], X[:, n_ctx:])
    loss = F.cross_entropy(logits.reshape(-1, N_CLASSES), y[:, n_ctx:].reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 250 == 0:
        print(f"step {step:5d} | prior NLL {loss.item():.3f} | {time.time()-t0:.0f}s")

# %% [markdown]
# ## 4. In-context learning on unseen datasets, with zero gradient steps
# We compare against classic learners that *train* on each dataset. The test
# tasks come from scikit-learn's `make_classification`, a different generator
# from our prior, so this is a (mild) out-of-prior test.

# %%
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

model.eval()
results = {"TinyPFN (ICL)": [], "LogReg": [], "kNN(k=7)": []}
for seed in range(30):
    Xr, yr = make_classification(
        n_samples=300, n_features=N_FEATURES, n_informative=3, n_redundant=1,
        flip_y=0.05, class_sep=1.0, random_state=seed,
    )
    Xtr, Xte, ytr, yte = Xr[:150], Xr[150:], yr[:150], yr[150:]
    sc = StandardScaler().fit(Xtr)       # match the prior's N(0, 1) scale
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    with torch.no_grad():
        logits = model(
            torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)[None],
            torch.tensor(ytr, device=DEVICE)[None],
            torch.tensor(Xte, dtype=torch.float32, device=DEVICE)[None],
        )
    results["TinyPFN (ICL)"].append(accuracy_score(yte, logits.argmax(-1).cpu().numpy()[0]))
    results["LogReg"].append(accuracy_score(yte, LogisticRegression().fit(Xtr, ytr).predict(Xte)))
    results["kNN(k=7)"].append(accuracy_score(yte, KNeighborsClassifier(7).fit(Xtr, ytr).predict(Xte)))

print("\nMean accuracy over 30 unseen datasets (150 train / 150 test rows each):")
for k, v in results.items():
    print(f"  {k:<14} {np.mean(v):.3f} ± {np.std(v):.3f}")
print("\nThe PFN never saw these datasets and took no gradient steps on them.")
print("Its 'learning algorithm' was itself learned from the prior.")
