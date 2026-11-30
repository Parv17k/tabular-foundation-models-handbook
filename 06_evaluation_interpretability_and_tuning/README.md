# Chapter 06 · Evaluation, Interpretability and Tuning

> **Summary**
> 1. **Evaluate like a benchmark maintainer:** a split that matches production, repeated cross-validation, proper scoring rules, several datasets, and uncertainty on every number.
> 2. **Probabilities matter.** Check calibration, and add **conformal prediction** when you need guaranteed coverage.
> 3. TFMs need little tuning. The main levers are ensemble size, softmax temperature, checkpoint choice, fine-tuning, and **ensembling a TFM with a GBDT**. Explain predictions with model-agnostic methods, and state their limitations.

**Prerequisites:** Chapters [02](../02_tabpfn_and_in_context_learning/README.md) and [04](../04_data_engineering_and_preprocessing/README.md). **Reading time:** about 90 minutes.

---

## 1. A fair comparison protocol

**The basics.** A comparison between models is fair when each model gets the same data, the same splits, a comparable tuning budget, and is scored with the same metrics. Everything else is advertising.

**How it works.**

```
for each dataset:
    for each repeat r = 1..R:                 # different random seeds
        for each fold k = 1..K:               # a split that matches production
            tune on inner folds, if tuning    # nested CV: never tune on the outer test fold
            fit on outer-train, score on outer-test
aggregate: per-dataset mean ± std  →  across datasets: average rank, normalized score or Elo
```

*Nested cross-validation* separates two jobs: inner folds choose hyperparameters, and outer folds estimate performance. Tuning and scoring on the same fold makes every tuned model look better than it is.

| Principle | Reason | Source |
|---|---|---|
| Equal or reported tuning budgets | Tuned versus untuned is not a fair contest | [TabArena](https://arxiv.org/abs/2506.16791) reports default, tuned and tuned + ensembled results separately |
| Many datasets, with rank-based tests | Single-dataset wins are often noise | [Demšar, JMLR 2006](https://www.jmlr.org/papers/v7/demsar06a.html) recommends the Friedman test with post-hoc tests |
| Proper scoring rules | They reward honest probabilities | [Gneiting & Raftery, JASA 2007](https://doi.org/10.1198/016214506000001437) |
| Report spread | Fold-to-fold variation often exceeds the gap between models | — |
| Do not select configurations on too few datasets | This produces "systematically over-optimistic performance estimates" | [Hog et al., 2026](https://arxiv.org/abs/2611.24214) |

### 1.1 Proper scoring rules

**The basics.** A *scoring rule* assigns a score to a probabilistic prediction once the outcome is known. It is *proper* if a model gets the best expected score by reporting its true beliefs, so it cannot gain by exaggerating confidence.

**How it works.** *Log loss* is −log p̂(true outcome): confident wrong predictions are punished severely. The *Brier score* is the squared difference between the predicted probability and the 0/1 outcome. Both are proper. Accuracy is not: it ignores confidence entirely.

**Example.** Two weather forecasters both "predict rain" on ten days, and it rains on seven. One said 70% each day, the other 99%. Accuracy cannot tell them apart, but log loss and Brier score correctly favour the first.

| Task | Ranking quality | Probability quality | Decision-facing |
|---|---|---|---|
| Binary classification | ROC AUC, PR AUC (imbalanced data) | Log loss, Brier | Precision at k, expected cost or profit |
| Multiclass | One-vs-rest AUC | Log loss | Macro-F1 |
| Regression | — | CRPS, pinball loss for predictive distributions | RMSE, MAE |

**Example from this repository.** `code/01_mini_arena.py` compares four models on four datasets with 5-fold CV (reference run with `--fast`, M1 CPU, log loss; lower is better):

| Dataset | TabICL | Logistic regression | HistGBDT | Random forest |
|---|---|---|---|---|
| breast_cancer | **0.061** | 0.074 | 0.105 | 0.116 |
| wine | **0.012** | 0.063 | 0.065 | 0.137 |
| digits (1K rows) | **0.016** | 0.100 | 0.101 | 0.346 |
| synthetic | **0.173** | 0.396 | 0.314 | 0.324 |
| **Average rank** | **1.00** | 2.50 | 2.75 | 3.75 |

The TFM ranked first on all four. The script also runs a **Friedman test**, which asks whether the models' ranks differ more than chance would explain: χ² = 9.30, p = 0.026. A significant result here still means little beyond these four small, hand-picked datasets, the regime where TabArena reports that foundation models excel. It says nothing about large, grouped or temporal data. When the Friedman test is significant, a post-hoc test such as Nemenyi's identifies which pairs differ ([Demšar, 2006](https://www.jmlr.org/papers/v7/demsar06a.html)).

---

## 2. Calibration

**The basics.** A model is *calibrated* if, among all cases where it predicts 80%, about 80% turn out positive. Good ranking (AUC) does not imply good calibration.

**How it works.**
- **Reliability diagram:** group predictions into confidence bins and plot the predicted probability against the observed frequency. A calibrated model lies on the diagonal.
- **Expected calibration error (ECE):** the weighted average gap between confidence and accuracy across bins (implemented in [`common/utils.py`](../common/utils.py)). ECE depends on the binning and can be gamed (always predicting the base rate is calibrated but useless), so report it alongside a proper scoring rule.
- **Fixes, fitted on held-out data:** *temperature scaling* divides logits by a single learned constant ([Guo et al., ICML 2017](https://arxiv.org/abs/1706.04599)); *Platt scaling* fits a logistic curve; *isotonic regression* fits a flexible monotone mapping ([Zadrozny & Elkan, KDD 2002](https://doi.org/10.1145/775047.775151)). In scikit-learn: `CalibratedClassifierCV`.

**Evidence on model families.** Modern deep networks tend to be over-confident ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)). Among classic models, max-margin methods such as boosted trees (in the AdaBoost sense) and SVMs push probabilities away from 0 and 1, while naive Bayes pushes them towards the extremes ([Niculescu-Mizil & Caruana, ICML 2005](https://doi.org/10.1145/1102351.1102430)). Modern GBDTs trained with log loss are usually better behaved, but still worth checking.

**TFMs and calibration.** PFNs are trained with log loss to approximate a posterior predictive distribution, so on in-distribution data their probabilities are often good out of the box. In `code/02_calibration_and_conformal.py` (3-class synthetic data), TabICL had log loss 0.393 and ECE 0.039, against 0.674 and 0.086 for HistGBDT. **Still verify on your own data.** A pre-registered clinical simulation concluded that TFMs "are not a shortcut to calibrated clinical risk prediction" ([Ebrahim, 2026](https://arxiv.org/abs/2610.39065)). A telecom study found one TFM's raw probabilities lost 15.7% of attainable campaign profit until recalibrated ([Polas, 2026](https://arxiv.org/abs/2611.12942)).

### 2.1 Regression: evaluating predictive distributions

**The basics.** A regression model can return a single number or a *distribution* of plausible values. TFMs return distributions: PFNs discretize the target range into buckets, a "Riemann distribution" whose bucket boundaries are chosen to have equal probability under the prior ([Müller et al., 2022](https://arxiv.org/abs/2112.10510)). TabICLv2 is pretrained with quantile (pinball) loss. A distribution is only useful if it is evaluated as a distribution.

**How it works.**

| Measure | What it checks | Notes |
|---|---|---|
| **Coverage** | The fraction of true values inside a nominal interval, e.g. [q₀.₁, q₀.₉] should cover about 80% | Too low means over-confident intervals |
| **Sharpness (width)** | The average interval width | Narrower is better *only at equal coverage* |
| **Pinball loss** | The quality of one quantile; proper for that quantile | `sklearn.metrics.mean_pinball_loss` |
| **CRPS** | The quality of the whole predictive distribution | A proper scoring rule ([Gneiting & Raftery, 2007](https://doi.org/10.1198/016214506000001437)); it is proportional to the pinball loss averaged over all quantile levels |

**Example.** `code/04_regression_uncertainty.py` predicts California house prices with 2,000 training rows and evaluates the nominal 80% interval on 2,000 test rows (M1 CPU):

| Model | Coverage (target 0.80) | Mean width | Mean pinball loss |
|---|---|---|---|
| TabICL, native quantiles | 0.779 | 0.897 | **0.0986** |
| HistGBDT, one quantile model per level | 0.608 | 0.911 | 0.1321 |
| TabICL + conformalized quantile regression | **0.787** | 0.910 | 0.0985 |

The GBDT quantile models produced intervals of similar width but covered only 61% of outcomes, so they were badly over-confident. The TFM's native intervals were close to nominal. Conformalized quantile regression (CQR) measures on a calibration set how far outcomes fall outside the interval and widens (or narrows) every interval by that amount. That restores the coverage guarantee under exchangeability ([Angelopoulos & Bates](https://arxiv.org/abs/2107.07511)). Here the adjustment was small, because the native intervals were already well calibrated.

**In practice.** Report coverage and width together. A model that always predicts a huge interval has perfect coverage and no value.

---

## 3. Conformal prediction

**The basics.** Conformal prediction wraps *any* model so that it outputs a **set** of plausible classes, or an **interval** for regression, guaranteed to contain the true answer with a chosen probability such as 90% ([Angelopoulos & Bates](https://arxiv.org/abs/2107.07511)).

**How it works (split conformal, classification).**

```
1. Split the data: train | calibration | test
2. Fit the model on train
3. For each calibration row compute a nonconformity score, e.g. s = 1 − p̂(true class)
4. q̂ = the ⌈(n + 1)(1 − α)⌉ / n empirical quantile of those scores
5. For a new input x: prediction set = { classes c : 1 − p̂(c | x) ≤ q̂ }
```

If the calibration and test data are *exchangeable* (roughly, drawn from the same distribution in no particular order), the set contains the true label with probability at least 1 − α. The guarantee is *marginal*: it holds on average over cases, not for each individual case.

**Example.** In the same script, split conformal with α = 0.10 on TabICL gave **empirical coverage 0.903** with an average set size of **1.04 classes**. The model was confident enough that most sets held a single class, and the guarantee held.

**In practice.**
- TFMs also produce native predictive distributions. `TabPFNRegressor.predict(X, output_type="quantiles", quantiles=[0.05, 0.5, 0.95])` returns quantiles, and `output_type="full"` the whole distribution. TabICLv2 regression is pretrained with quantile (pinball) loss. These are *model-based* intervals; wrap them with conformal calibration when a guarantee is required.
- Exchangeability fails under time drift. Use time-aware variants, and recalibrate regularly.

---

## 4. Interpretability

**The basics.** Interpretability methods answer "which inputs drive the model's predictions?", globally (across the dataset) or locally (for one prediction).

**How it works.**

| Method | Question it answers | Cost with a TFM | Source |
|---|---|---|---|
| **Permutation importance** | How much does performance drop if feature *j* is shuffled? | features × repeats prediction calls | [Breiman, 2001](https://doi.org/10.1023/A:1010933404324); `sklearn.inspection.permutation_importance` |
| **SHAP** | How much does each feature push this prediction up or down, using Shapley values from game theory? | Many forward passes per explained row | [Lundberg & Lee, NeurIPS 2017](https://arxiv.org/abs/1705.07874) |
| **TreeSHAP** | Exact, fast SHAP for tree models | Not applicable to TFMs, but useful for a distilled tree student | [Lundberg et al., *Nature Machine Intelligence* 2020](https://doi.org/10.1038/s42256-019-0138-9) |
| **TFM-specific tooling** | Optimized SHAP, feature selection, partial dependence | Optimized | `tabpfn-extensions` (`interpretability`); `pip install "tabicl[shap]"`. The TabPFN-3 report states SHAP computation is "up to 120x faster" |
| **Partial dependence / ICE** | The average or per-row effect of changing one feature | grid size × prediction calls | `sklearn.inspection` |

**Example.** `code/03_interpretability.py` computes permutation importance for TabICL and HistGBDT on the breast-cancer data. The rank correlation of the two importance orderings was 0.48. Both models rely on the same *groups* of size and texture features, but they spread importance differently across correlated members of those groups.

**Limitations to state in any model review.**
1. **Importance is not causation.**
2. **Correlated features share or steal importance.** Shuffling one of two correlated features creates unrealistic rows, and the model is evaluated where it has never seen data. [Hooker, Mentch & Zhou (2021)](https://doi.org/10.1007/s11222-021-10057-z) show that such permutation methods force extrapolation.
3. **A TFM's explanation depends on its context.** Change the context and attributions can change, even with identical weights. Version explanations with the context.
4. **Regulated settings.** A distilled GBDT student with TreeSHAP can be easier to justify, provided its fidelity to the TFM is validated ([Chapter 07](../07_production_and_mlops_at_scale/README.md)).

---

## 5. Tuning a TFM

**The basics.** TFMs are designed to work with defaults, but several settings matter when defaults are not enough.

| Lever, in increasing effort | Effect | Where |
|---|---|---|
| **Ensemble size** | More members, each a different randomized view of the data: usually more accurate and slower | `n_estimators` (TabPFN, TabICL) |
| **Softmax temperature** | Sharper or softer class probabilities | `softmax_temperature` (both) |
| **Built-in presets and metric-aware tuning** | Vendor-provided configurations | TabPFN: `inference_config`, `eval_metric`, `tuning_config`, `presets` (check your version's documentation) |
| **Checkpoint choice** | Faster or more accurate variants; real-data variants | e.g. TabPFN-3.5 versus 3.5-Fast; Real-TabPFN |
| **Ensembling with a GBDT** | Averaging or stacking predictions from different model families | Cross-model ensembles "advance the state-of-the-art" ([TabArena](https://arxiv.org/abs/2506.16791)) |
| **Fine-tuning** | Gradient updates on your data | TabPFN fine-tuning; `FinetunedTabICLClassifier` ([den Breejen et al., 2024](https://arxiv.org/abs/2405.13396)) |

**In practice.** Tune with nested cross-validation or a separate validation split, never on the test data.

---

## Common Pitfalls

| Pitfall | Remedy |
|---|---|
| Declaring a winner from one split | Repeated cross-validation on several datasets; report standard deviations |
| Reporting accuracy only | Add log loss or Brier score and a reliability diagram |
| Calibrating on the training fold | Use a held-out calibration split or `CalibratedClassifierCV` |
| Conformal prediction on drifting data | The guarantee needs exchangeability. Use time-aware variants and recalibrate |
| SHAP for 10,000 rows with a TFM on a CPU | Explain a sample, use optimized tooling, or explain a distilled tree |
| A process hangs when LightGBM and a PyTorch TFM run in one Python process (observed on macOS) | Both ship their own OpenMP runtime. Run them in separate processes, or use scikit-learn's HistGradientBoosting next to the TFM |

---

## Interview Questions

<details><summary><b>Q1. Why prefer log loss to accuracy when comparing TFMs and GBDTs?</b></summary>

Log loss is a strictly proper scoring rule: it is optimized only by reporting true probabilities, so it rewards well-calibrated, confident-when-correct models. Accuracy ignores confidence and depends on a threshold. TFMs often differ from GBDTs mainly in probability quality, which accuracy cannot see.
</details>

<details><summary><b>Q2. Explain split conformal prediction and its guarantee.</b></summary>

Hold out a calibration set and compute nonconformity scores, such as one minus the probability of the true class. Take the ⌈(n+1)(1−α)⌉/n quantile, and predict every class whose score falls below it. If calibration and test data are exchangeable, the set contains the true label with probability at least 1−α, on average over cases.
</details>

<details><summary><b>Q3. How would you explain a TFM's predictions to a regulator?</b></summary>

Use model-agnostic attributions (SHAP or permutation importance) computed with the production context, with stated caveats about correlated features and context dependence. Alternatively, distill to a GBDT, validate its agreement with the TFM, and explain the student with TreeSHAP. Document the context data as part of the model.
</details>

<details><summary><b>Q4. How do you evaluate prediction intervals from a regression model?</b></summary>

Check coverage (the share of outcomes inside a nominal interval should match its level) and sharpness (mean width), together, because a very wide interval trivially covers everything. Score individual quantiles with pinball loss and whole distributions with CRPS, both proper scoring rules. If coverage is off, conformalized quantile regression can restore it on exchangeable data.
</details>

<details><summary><b>Q5. Your Friedman test is significant. What next?</b></summary>

Run a post-hoc test such as Nemenyi's to find which pairs of models differ, and report average ranks with a critical-difference interval (Demšar, 2006). Then check whether the datasets are representative of your use case: significance on an unrepresentative sample does not transfer.
</details>

<details><summary><b>Q6. Which tuning levers matter most for a TFM?</b></summary>

Ensemble size and softmax temperature (cheap), checkpoint choice, ensembling with a GBDT, and then fine-tuning (expensive, with an overfitting risk on small data). Classic hyperparameter search matters far less than for GBDTs or deep networks.
</details>

---

**Next:** [Chapter 07: Production and MLOps at Scale](../07_production_and_mlops_at_scale/README.md)
