# Chapter 01 · Tabular Foundations

> **Summary**
> 1. Tabular data is *heterogeneous*. Every column has its own meaning, unit and distribution. Methods built for images and text, which assume neighbouring inputs are related, did not transfer well.
> 2. For about a decade, **gradient-boosted decision trees (GBDTs)** were the default choice. The reasons are now well understood and come down to *inductive bias*.
> 3. Every later chapter measures foundation models against a **strong, honestly evaluated GBDT baseline**. This chapter shows how to build one.

**Prerequisites:** basic Python; the idea of a train/test split. **Reading time:** about 60 minutes.

**How each concept is presented in this handbook:** *The basics* (what it is, in plain words) → *How it works* (the mechanism) → *Example* (a concrete case or analogy) → *In practice* (why it matters on real projects) → reference to the primary source.

---

## 1. What makes data "tabular"

**The basics.** A table stores examples as rows and attributes as columns: one row per customer, loan, patient or machine, and one column per measured property. Unlike the pixels of an image or the words of a sentence, the columns of a table are *not interchangeable*: column 3 might be age in years, and column 4 a product category code.

**How it works.** Three properties distinguish tables from other data types:

| Property | Images / text | Tables |
|---|---|---|
| Are neighbouring inputs related? | Yes. Adjacent pixels and adjacent words are correlated | **No.** Column order is arbitrary |
| Do all inputs share one unit? | Yes. Pixel intensities, tokens | **No.** Years, currency, counts and category codes mix freely |
| Typical data size | Millions of examples | Often **hundreds to tens of thousands** of rows |

Tables also commonly contain missing values, categorical columns with many levels, and heavy-tailed numeric distributions.

**Example.** A loan dataset with columns `age`, `income`, `employment_type`, `num_late_payments`. Swapping the order of `age` and `income` changes nothing about the problem. Swapping two pixels in an image changes the picture.

**In practice.** Architectures such as convolutional networks (which exploit spatial locality) and language models (which exploit word order) rely on structure that tables do not have. A model for tables has to work without that structure.

---

## 2. Inductive bias: why trees dominated

**The basics.** An *inductive bias* is the set of assumptions a learning algorithm uses to generalize from finite training data. Every learner has one. A good inductive bias matches the structure of the problem.

**How it works.** [Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022, Datasets & Benchmarks)](https://arxiv.org/abs/2207.08815) benchmarked tree-based models and neural networks on 45 curated datasets. They found that tree-based models "remain state-of-the-art on medium-sized data (~10K samples) even without accounting for their superior speed." They then isolated three properties of tabular data that trees handle well and standard neural networks do not:

1. **Uninformative features.** Real tables contain many columns that do not help predict the target. A tree simply never splits on them. A neural network must learn to assign them near-zero weight, and its performance degrades as their number grows.
2. **Orientation of the data.** Each column is meaningful on its own. Trees split on one column at a time. A multilayer perceptron's first layer mixes all columns together, and its learning procedure is unaffected by rotating the feature space, so it cannot exploit the fact that individual columns carry meaning. The authors showed that rotating the data hurts trees badly but barely changes MLPs.
3. **Irregular functions.** Real targets often change abruptly: a risk score that jumps once a customer has more than three late payments. Trees are piecewise-constant, so jumps are natural. Neural networks are biased toward smooth functions.

**Example.** Run `code/02_inductive_bias_demo.py`. On a synthetic problem, adding 128 pure-noise columns lowered a GBDT's ROC AUC from 0.954 to 0.934, but an MLP's from 0.934 to 0.810 (reference run on an Apple M1 CPU).

**In practice.** Other large studies agree on the overall picture:
- [Shwartz-Ziv & Armon (*Information Fusion*, 2022)](https://arxiv.org/abs/2106.03253) found XGBoost outperformed the deep models they evaluated, including on the datasets those models were originally proposed with.
- [Borisov et al. (*IEEE TNNLS*, 2024)](https://arxiv.org/abs/2110.01889) surveyed the field and concluded that GBDT ensembles still generally outperformed deep models on heterogeneous tabular data.
- [McElfresh et al. (NeurIPS 2023, D&B)](https://arxiv.org/abs/2305.02997) compared 19 algorithms on 176 datasets. They concluded that the "NN vs. GBDT" debate is overemphasized: often the difference is negligible, or light tuning of a GBDT matters more than the choice of model family. The notable exception was **TabPFN**, which outperformed all other algorithms on average. That is the subject of [Chapter 02](../02_tabpfn_and_in_context_learning/README.md).

> **Key insight.** Trees did not win through some special property of tables. They won because their inductive bias matches tabular structure. Tabular foundation models succeed largely because they *learn* a suitable inductive bias from millions of synthetic tables, instead of relying on a hand-designed one.

---

## 3. Gradient boosting

**The basics.** Gradient boosting builds a strong model by adding many small decision trees one after another. Each new tree corrects the errors the current ensemble still makes.

**How it works.** The method was formalized by [Friedman (*Annals of Statistics*, 2001)](https://doi.org/10.1214/aos/1013203451):

```
F₀(x)  = a constant (e.g. the mean target)
for m = 1 … M:
    rᵢ = −∂L(yᵢ, F(xᵢ)) / ∂F(xᵢ)          ← "pseudo-residuals": the negative gradient of the loss
    fit a small tree hₘ to predict rᵢ from xᵢ
    Fₘ(x) = Fₘ₋₁(x) + η · hₘ(x)           ← η is the learning rate (shrinkage)
```

For squared error the pseudo-residuals are ordinary residuals (y − prediction). For log loss they are the difference between the label and the predicted probability. The learning rate η shrinks each step: a smaller η with more trees usually generalizes better. **Early stopping** monitors a validation set and stops adding trees when validation loss stops improving, which selects the number of trees automatically.

**Example.** Think of a team of editors improving a draft. The first editor writes a rough version, and each following editor fixes only the remaining mistakes. No single editor is excellent, but the sequence converges on a good result.

**In practice.** The learning rate, tree depth or number of leaves, and early stopping are the parameters that matter most. A GBDT run with library defaults and no early stopping is a weak baseline. Comparisons against such baselines overstate the benefit of newer models, a point made explicitly by several benchmark papers ([McElfresh et al., 2023](https://arxiv.org/abs/2305.02997); [Holzmüller et al., 2024](https://arxiv.org/abs/2407.04491)).

### 3.1 The three main libraries

All three implement gradient boosting. They differ in engineering choices that affect speed and categorical handling.

| Library | Distinguishing ideas | Source |
|---|---|---|
| **XGBoost** | A regularized objective (penalties on tree complexity), sparsity-aware split finding for missing values, and a cache-aware, distributed system design | [Chen & Guestrin, KDD 2016](https://arxiv.org/abs/1603.02754) |
| **LightGBM** | Histogram-based split finding; **GOSS** (Gradient-based One-Side Sampling) keeps rows with large gradients and samples rows with small ones; **EFB** (Exclusive Feature Bundling) merges sparse features that are rarely non-zero together. The paper reports training speed-ups of over 20× at almost the same accuracy | [Ke et al., NeurIPS 2017](https://proceedings.neurips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree.pdf) |
| **CatBoost** | **Ordered target statistics** encode categories using only the targets of rows that come earlier in a random permutation, and **ordered boosting** applies the same idea to gradient estimates. Both prevent target leakage | [Prokhorenkova et al., NeurIPS 2018](https://arxiv.org/abs/1706.09516) |

scikit-learn's `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` are histogram-based implementations inspired by LightGBM. They support missing values and categorical features natively and need no extra dependency.

### 3.2 Strong default parameters

**The basics.** Most practitioners do not tune every model extensively, so the quality of *default* settings has a large effect on real-world results.

**How it works.** [Holzmüller, Grinsztajn & Steinwart (NeurIPS 2024)](https://arxiv.org/abs/2407.04491) "meta-tuned" default parameters for GBDTs and for an improved MLP (RealMLP) on 118 datasets, then evaluated them on 90 different datasets. The improved defaults came close to per-dataset hyperparameter optimization.

**In practice.** When comparing models, give every model a comparable tuning budget, or report the budget explicitly ([Chapter 06](../06_evaluation_interpretability_and_tuning/README.md)).

---

## 4. Deep learning for tables before foundation models

**The basics.** Between 2019 and 2025, researchers designed many neural architectures specifically for tables. They are trained from scratch on each dataset, unlike foundation models. Knowing them helps when reading benchmarks, which include them as baselines.

**How it works.** Three ideas recur:

1. **Better handling of individual features.** FT-Transformer turns every feature into its own token before applying a Transformer. Numerical-feature embeddings map each scalar to a vector using piecewise-linear or periodic functions, which lets a network represent sharp changes in a single feature, similar to a tree split.
2. **Retrieval.** TabR and ModernNCA predict a row partly by looking up similar training rows. This idea reappears in foundation models, where test rows *attend* to training rows.
3. **Ensembling.** TabM trains one network that behaves like an ensemble of MLPs with mostly shared weights. Averaging multiple predictions reduces variance.

| Model | One-line idea | Source |
|---|---|---|
| Tuned MLP / ResNet | Plain networks, properly regularized, are strong baselines | [Kadra et al., NeurIPS 2021](https://arxiv.org/abs/2106.11189); [Gorishniy et al., NeurIPS 2021](https://arxiv.org/abs/2106.11959) |
| TabNet | Sequential attention selects which features to use at each step | [Arik & Pfister, AAAI 2021](https://arxiv.org/abs/1908.07442) |
| TabTransformer | Transformer applied to embeddings of categorical features | [Huang et al., 2020](https://arxiv.org/abs/2012.06678) |
| FT-Transformer | Every feature becomes a token, then a standard Transformer | [Gorishniy et al., NeurIPS 2021](https://arxiv.org/abs/2106.11959) |
| SAINT | Attention across rows as well as columns, plus contrastive pretraining | [Somepalli et al., 2021](https://arxiv.org/abs/2106.01342) |
| Numerical embeddings | Piecewise-linear and periodic encodings of numbers | [Gorishniy et al., NeurIPS 2022](https://arxiv.org/abs/2203.05556) |
| TabR | Feed-forward network with a learned nearest-neighbour retrieval module | [Gorishniy et al., ICLR 2024](https://arxiv.org/abs/2307.14338) |
| ModernNCA | Neighbourhood Components Analysis modernized with deep representations | [Ye et al., ICLR 2025](https://arxiv.org/abs/2407.03257) |
| RealMLP | Carefully engineered MLP with meta-tuned defaults | [Holzmüller et al., NeurIPS 2024](https://arxiv.org/abs/2407.04491) |
| TabM | One MLP that efficiently imitates an ensemble of MLPs | [Gorishniy et al., ICLR 2025](https://arxiv.org/abs/2410.24210) |

**In practice.** On larger datasets with generous tuning budgets and ensembling, these models can match or beat GBDTs ([TabArena, Erickson et al., 2025](https://arxiv.org/abs/2506.16791)). They cost more compute and engineering effort than GBDTs and are mostly used where neural architectures bring other benefits, such as combining tables with text or images.

---

## 5. Building an honest baseline

**The basics.** A baseline is the reference model every new approach must beat. An honest baseline is one that a competent practitioner would actually deploy, evaluated the same way as the challenger.

**How it works.** `code/01_gbdt_baseline.py` follows four rules:
1. **Hold out a test set and touch it once.** All model selection happens with cross-validation on the training portion.
2. **Stratify** the split so class proportions are preserved.
3. **Fit preprocessing inside the pipeline**, so scaling and encoding are learned separately on each fold ([Chapter 04](../04_data_engineering_and_preprocessing/README.md) explains why).
4. **Report mean and standard deviation** across folds, using a ranking metric (ROC AUC) and a probabilistic one (log loss).

**Example.** Reference run on the breast-cancer dataset (5-fold CV, Apple M1 CPU):

| Model | ROC AUC (mean ± std) | Log loss (mean ± std) |
|---|---|---|
| Logistic regression | 0.9945 ± 0.0056 | 0.0857 ± 0.0213 |
| Random forest | 0.9861 ± 0.0157 | 0.2088 ± 0.1813 |
| HistGradientBoosting | 0.9906 ± 0.0084 | 0.1462 ± 0.0892 |
| LightGBM | 0.9952 ± 0.0038 | 0.1776 ± 0.0925 |

On this small, nearly linearly separable dataset, logistic regression is as good as the boosted trees. The fold-to-fold standard deviations are larger than most of the differences between models. Both observations are reminders not to over-interpret single comparisons.

### 5.1 Baselines by task type

**The basics.** The right baseline and metrics depend on the task. Always include one *simple* model: if it matches a complex one, prefer the simple one.

| Task | Simple baseline | Strong baseline | Primary metrics |
|---|---|---|---|
| Binary classification | Logistic regression (scaled features, in a pipeline) | GBDT with early stopping | Log loss, ROC AUC; PR AUC if imbalanced |
| Multiclass classification | Multinomial logistic regression | GBDT with early stopping | Log loss, macro-F1 |
| Regression | Linear or ridge regression | GBDT with early stopping | RMSE or MAE; pinball loss for intervals |

**Example.** In the run above, logistic regression matched the boosted trees on ROC AUC and had the best log loss. On a small, nearly linearly separable dataset, extra model capacity buys nothing.

**In practice.** Keep the baseline's numbers: [Chapter 02](../02_tabpfn_and_in_context_learning/README.md) compares a foundation model against them on the same split.

---

## Common Pitfalls

| Pitfall | Consequence | Remedy |
|---|---|---|
| Comparing a tuned new model with an untuned GBDT | The new model's advantage is overstated | Use early stopping and good defaults; report each model's tuning budget |
| Reporting one train/test split | Random variation is mistaken for a real difference | Repeated cross-validation with reported spread ([Ch. 06](../06_evaluation_interpretability_and_tuning/README.md)) |
| Using accuracy on imbalanced data | A model that always predicts the majority class looks good | ROC AUC, PR AUC and log loss |
| Fitting scaling or encoding on all data before splitting | Information from the validation folds leaks into training | Fit preprocessing inside the cross-validation pipeline ([Ch. 04](../04_data_engineering_and_preprocessing/README.md)) |

---

## Interview Questions

<details><summary><b>Q1. Why did GBDTs dominate tabular data for so long?</b></summary>

Their inductive bias matches tabular structure. Grinsztajn et al. (2022) identified three reasons: trees ignore uninformative features, split on one column at a time (respecting column meaning), and represent irregular, non-smooth functions easily. They are also fast on CPUs, handle missing values natively and need little preprocessing.
</details>

<details><summary><b>Q2. What does it mean that an MLP is "rotation-invariant", and why does it matter for tables?</b></summary>

An MLP's first layer forms linear combinations of all inputs, so its training procedure gives equivalent results if the feature space is rotated. On tables, individual columns carry meaning. A learner indifferent to orientation cannot exploit "this single column is what matters". Grinsztajn et al. showed that rotating the data hurts trees but barely affects MLPs. That means the original orientation carries information MLPs do not use.
</details>

<details><summary><b>Q3. What are the pseudo-residuals in gradient boosting?</b></summary>

The negative gradient of the loss with respect to the current prediction, evaluated at each training row. Each new tree is fitted to them. For squared error they equal ordinary residuals. For log loss they equal label minus predicted probability (Friedman, 2001).
</details>

<details><summary><b>Q4. Contrast XGBoost, LightGBM and CatBoost in one sentence each.</b></summary>

XGBoost: regularized boosting with sparsity-aware split finding and a scalable system design. LightGBM: histogram splits with gradient-based sampling (GOSS) and feature bundling (EFB) for speed. CatBoost: ordered target statistics and ordered boosting for leakage-free categorical handling.
</details>

<details><summary><b>Q5. What did the TabZilla study conclude about neural networks versus GBDTs?</b></summary>

That the debate is overemphasized. On many datasets the difference is negligible, or light GBDT tuning matters more than the choice of model family. TabPFN was the notable exception, performing best on average.
</details>

---

## References for This Chapter

Full, verified entries are in [REFERENCES.md](../REFERENCES.md). Recommended reading order:
1. Grinsztajn et al. (2022), [arXiv:2207.08815](https://arxiv.org/abs/2207.08815): why trees win
2. Friedman (2001), [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451): gradient boosting
3. McElfresh et al. (2023), [arXiv:2305.02997](https://arxiv.org/abs/2305.02997): when neural networks win
4. Prokhorenkova et al. (2018), [arXiv:1706.09516](https://arxiv.org/abs/1706.09516): categorical features without leakage

**Next:** [Chapter 02: TabPFN and In-Context Learning](../02_tabpfn_and_in_context_learning/README.md)
