# %% [markdown]
# # 02 · Random split vs GroupKFold on grouped data
#
# Each "patient" contributes several rows that share a patient-specific
# offset. A random split puts the same patient in train and test, so a model
# can memorize patients. GroupKFold measures what matters in production:
# performance on **new** patients.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

rng = np.random.default_rng(0)
n_groups, rows_per_group, n_feat = 150, 8, 6
groups = np.repeat(np.arange(n_groups), rows_per_group)
patient_effect = rng.normal(0, 2.0, size=(n_groups, n_feat))[groups]  # identity signal
X = patient_effect + rng.normal(0, 1.0, size=(len(groups), n_feat))
patient_label = rng.integers(0, 2, n_groups)                          # label depends on patient
flip = rng.random(len(groups)) < 0.1
y = np.where(flip, 1 - patient_label[groups], patient_label[groups])
# features carry only a weak *generalizable* signal about the label:
X[:, 0] += 2.0 * (y - 0.5)

models = {"HistGBDT": HistGradientBoostingClassifier(random_state=0)}
try:
    from common.utils import get_tfm_classifier

    name, tfm = get_tfm_classifier(n_estimators=4)
    models[name] = tfm
except ImportError:
    pass

for name, model in models.items():
    rnd = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          scoring="roc_auc").mean()
    grp = cross_val_score(model, X, y, cv=GroupKFold(5), groups=groups, scoring="roc_auc").mean()
    print(f"{name:<9} random-split AUC={rnd:.3f}  |  GroupKFold AUC={grp:.3f}  "
          f"(optimism = {rnd - grp:+.3f})")
print("\nThe random split rewards memorizing patients; GroupKFold shows real generalization.")
