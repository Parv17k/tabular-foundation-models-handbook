# %% [markdown]
# # 01 · Distill a TFM teacher into a fast GBDT student
#
# Knowledge distillation (Hinton, Vinyals & Dean, 2015, arXiv:1503.02531):
# train a small "student" to imitate a large "teacher's" soft predictions.
# TabPFN-2.5 ships a distillation engine to MLPs and tree ensembles
# (arXiv:2511.08667). This script is a minimal, vendor-neutral recipe.
#
# Recipe
#   1. Teacher = TFM with the training set as context.
#   2. Build a transfer set = training rows + synthetic rows near them
#      (Gaussian jitter in standardized space). More inputs give the student
#      more of the teacher's function to imitate.
#   3. Label the transfer set with the teacher's probabilities (soft labels)
#      and fit a GBDT *regressor* on the teacher's log-odds.
#   4. Validate fidelity (agreement with teacher) AND accuracy (vs truth).

# %%
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.utils import get_tfm_classifier

X, y = make_classification(n_samples=3500, n_features=12, n_informative=7,
                           n_clusters_per_class=3, flip_y=0.03, random_state=7)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=1500, stratify=y, random_state=0)

# %% 1. Teacher
name, teacher = get_tfm_classifier(n_estimators=4)
teacher.fit(X_tr, y_tr)
t0 = time.perf_counter(); p_teacher_te = teacher.predict_proba(X_te)[:, 1]
t_teacher = (time.perf_counter() - t0) / len(X_te) * 1e3

# %% 2. Transfer set: real rows + jittered copies
rng = np.random.default_rng(0)
mu, sd = X_tr.mean(0), X_tr.std(0)
n_aug = 2
X_aug = np.vstack([X_tr] + [X_tr + rng.normal(0, 0.3, X_tr.shape) * sd for _ in range(n_aug)])

# %% 3. Soft labels -> regress the teacher's log-odds
eps = 1e-4
p_soft = np.clip(teacher.predict_proba(X_aug)[:, 1], eps, 1 - eps)
student = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, random_state=0)
student.fit(X_aug, np.log(p_soft / (1 - p_soft)))


def student_proba(Xq):
    return 1.0 / (1.0 + np.exp(-student.predict(Xq)))


t0 = time.perf_counter(); p_student_te = student_proba(X_te)
t_student = (time.perf_counter() - t0) / len(X_te) * 1e3

# %% Baseline: the same GBDT family trained directly on hard labels
direct = HistGradientBoostingClassifier(max_iter=800, learning_rate=0.05, random_state=0).fit(X_tr, y_tr)
p_direct = direct.predict_proba(X_te)[:, 1]

# %% 4. Validate
agree = np.mean((p_student_te > 0.5) == (p_teacher_te > 0.5))
print(f"{'model':<28}{'test AUC':>9}{'ms/row (batch)':>16}")
print(f"{name + ' teacher':<28}{roc_auc_score(y_te, p_teacher_te):>9.4f}{t_teacher:>16.4f}")
print(f"{'GBDT student (distilled)':<28}{roc_auc_score(y_te, p_student_te):>9.4f}{t_student:>16.4f}")
print(f"{'GBDT direct (hard labels)':<28}{roc_auc_score(y_te, p_direct):>9.4f}")
print(f"\nTeacher-student decision agreement on test: {agree:.3f}")
print("Ship the student only if its accuracy loss vs the teacher is acceptable,")
print("and re-validate after every context refresh of the teacher.")
