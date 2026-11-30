# %% [markdown]
# # 02 · Inductive bias in miniature: uninformative features
#
# Grinsztajn et al. (NeurIPS 2022, arXiv:2207.08815) found that neural nets
# suffer more than trees when you add uninformative features. This script
# reproduces the *direction* of that effect on a small synthetic problem. It is
# a teaching demo, not a benchmark.

# %%
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
X, y = make_classification(
    n_samples=2000, n_features=8, n_informative=6, n_redundant=0,
    n_clusters_per_class=3, class_sep=1.0, random_state=0,
)

models = {
    "HistGBDT": HistGradientBoostingClassifier(random_state=0),
    "MLP": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 128), max_iter=400,
                      early_stopping=True, random_state=0),
    ),
}
cv = StratifiedKFold(5, shuffle=True, random_state=0)

print(f"{'noise cols':>10} | " + " | ".join(f"{m:>9}" for m in models))
for n_noise in [0, 16, 64, 128]:
    Xn = np.hstack([X, rng.normal(size=(X.shape[0], n_noise))]) if n_noise else X
    scores = [cross_val_score(m, Xn, y, cv=cv, scoring="roc_auc").mean() for m in models.values()]
    print(f"{n_noise:>10} | " + " | ".join(f"{s:>9.4f}" for s in scores))

print("\nExpected pattern: the MLP column drops faster than the GBDT column as noise grows.")
