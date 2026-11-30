# %% [markdown]
# # 03 · One pipeline for mixed-type data (GBDT and TFM)
#
# Dataset: OpenML "adult" (income > 50K). Mixed numeric and categorical
# columns, with missing values. Needs internet on the first run (cached after).
# We subsample to 3,000 training rows so a TFM runs on a laptop CPU.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector as selector
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from common.utils import get_tfm_classifier, timer

adult = fetch_openml("adult", version=2, as_frame=True)
X, y = adult.data, (adult.target == ">50K").astype(int).to_numpy()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, train_size=3000, test_size=2000,
                                          stratify=y, random_state=0)
cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
print(f"{X.shape[1]} columns, {len(cat_cols)} categorical; missing cells in train: "
      f"{int(X_tr.isna().sum().sum())}")


def make_pre():
    return ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                encoded_missing_value=-1),
          selector(dtype_include=["category", "object"]))],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


# The ColumnTransformer outputs categorical columns first.
cat_idx = list(range(len(cat_cols)))

pipes = {
    "HistGBDT": Pipeline([
        ("pre", make_pre()),
        ("clf", HistGradientBoostingClassifier(categorical_features=cat_idx, random_state=0)),
    ]),
}
name, tfm = get_tfm_classifier()
pipes[name] = Pipeline([("pre", make_pre()), ("clf", tfm)])
# With TabPFN you can pass the indices explicitly:
#   TabPFNClassifier(categorical_features_indices=cat_idx)

for label, pipe in pipes.items():
    with timer(label):
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
    print(f"  {label:<9} AUC={roc_auc_score(y_te, p):.4f}  log loss={log_loss(y_te, p):.4f}")
