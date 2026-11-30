# Chapter 02 · TabPFN and In-Context Learning for Tables

> **Summary**
> 1. A tabular foundation model (TFM) is a transformer **trained once, on millions of synthetic datasets, to perform learning itself**. On your data, "training" is a single forward pass.
> 2. The theory is the **Prior-Data Fitted Network** (PFN). Training on tasks sampled from a prior makes the network approximate Bayesian prediction under that prior.
> 3. The TabPFN line grew from ≤1,000 rows (2023) to ≤10,000 rows (*Nature*, 2025) and up to 1,000,000 rows (TabPFN-3 and 3.5, 2026). Other model families follow the same recipe ([Chapter 03](../03_the_modern_tabular_landscape/README.md)).

**Prerequisites:** [Chapter 01](../01_tabular_foundations/README.md); a high-level idea of what a neural network is. **Reading time:** about 90 minutes.

<p align="center"><img src="../assets/icl_vs_classic.svg" alt="Classic training versus in-context learning" width="900"></p>

---

## 1. Attention, the one mechanism you need

**The basics.** *Attention* lets each element of an input look at every other element and decide how much to use it. A transformer is a stack of attention layers ([Vaswani et al., NeurIPS 2017](https://arxiv.org/abs/1706.03762)).

**How it works.** Each element produces three vectors: a *query* (what am I looking for?), a *key* (what do I contain?) and a *value* (what do I pass on?). The output for an element is a weighted average of all values, where the weights come from how well its query matches each key:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V
$$

Computing all pairwise query–key scores costs time proportional to the *square* of the number of elements. That cost explains most of the scaling engineering in [Chapter 05](../05_overcoming_scale_limits/README.md).

**Example.** When an analyst evaluates a new loan application, they mentally pull up the most similar past applications and weigh their outcomes. Attention does the same thing, with learned notions of "similar" and "how much to weigh".

**In practice.** In a TFM, the elements are rows (or cells) of your table. Test rows attend to training rows, which is how the model "uses" your training data without being trained on it.

---

## 2. In-context learning

**The basics.** *In-context learning* (ICL) means performing a new task from examples given in the input, without changing the model's weights. The term became widely known when large language models were shown to perform tasks from a few examples in a prompt ([Brown et al., NeurIPS 2020](https://arxiv.org/abs/2005.14165)).

**How it works.** A TFM receives the full labelled training set (the *context*) and the unlabelled test rows (the *queries*) as one input. A single forward pass outputs a predictive distribution for every query.

| | Classic ML (e.g. XGBoost) | Tabular foundation model |
|---|---|---|
| What `fit()` does | Many optimization steps on *your* data | Validates, preprocesses and stores *your* data as context |
| What is learned per dataset | The model's parameters | Nothing. The parameters were learned once, in pretraining |
| Hyperparameter tuning | Usually needed | Defaults usually work well |
| Where compute is spent | Training | Prediction (a transformer pass over context and queries) |

**Example.** An experienced radiologist reading a new scan does not retrain their brain. Years of prior experience have taught them *how to learn* from the case notes in front of them. A TFM's pretraining plays the role of those years of experience.

**In practice.** Because nothing is trained per dataset, a TFM gives a strong first model in seconds to minutes. The cost moves to inference, which matters for serving ([Chapter 07](../07_production_and_mlops_at_scale/README.md)).

---

## 3. Prior-Data Fitted Networks: the theory

**The basics.** A PFN is a transformer trained to approximate Bayesian prediction, using only synthetic data drawn from a *prior*: a program that generates plausible datasets ([Müller, Hollmann, Pineda Arango, Grabocka & Hutter, ICLR 2022](https://arxiv.org/abs/2112.10510)).

**How it works.** Bayesian prediction for a new input `x*`, given observed data `D`, uses the **posterior predictive distribution** (PPD):

$$
p(y^* \mid x^*, D) = \int p(y^* \mid x^*, \phi)\, p(\phi \mid D)\, d\phi
$$

Here `φ` is the unknown data-generating mechanism. The integral averages predictions over all mechanisms consistent with the data. It is almost never computable in closed form. A PFN learns to approximate it directly:

1. Sample a mechanism `φ` from the prior.
2. Sample a dataset from `φ` and hide one label `y*`.
3. Train the network `q_θ(y* | x*, D)` to predict the hidden label, with ordinary cross-entropy loss.
4. Repeat millions of times with fresh mechanisms.

Müller et al. show that minimizing this loss is equivalent to minimizing the expected KL divergence between the network's output and the true PPD under the prior. They report that PFNs "can near-perfectly mimic Gaussian processes", with over 200-fold speedups compared with existing methods in several setups.

<p align="center"><img src="../assets/pfn_pipeline.svg" alt="PFN pretraining and inference pipeline" width="900"></p>

**Example.** A flight simulator trains pilots on thousands of simulated flights, including rare emergencies, before they fly a real aircraft. The prior is the simulator, and the realism and variety of its scenarios determine how well skills transfer to real flights.

**In practice.** The prior is the most important design decision. A PFN can only approximate Bayesian prediction *for the kinds of data its prior generates*. The Mitra authors put it directly: this "shifts the focus in tabular machine learning from model architecture design to the design of synthetic datasets" ([Zhang et al., NeurIPS 2025](https://arxiv.org/abs/2510.21204)).

---

## 4. The prior: structural causal models

**The basics.** Most TFM priors are built from **structural causal models** (SCMs): directed graphs in which each variable is computed from its parent variables plus noise.

**How it works.** To generate one synthetic dataset, the TabPFN v2 prior samples a random graph, assigns a random function to each edge, draws noise, and reads some nodes off as features and one as the target. The *Nature* paper describes edge functions that include small neural networks with random activations, discretization into categories, decision-tree rules, and Gaussian noise, plus post-processing such as warping, quantization and missing values ([Hollmann et al., 2025](https://doi.org/10.1038/s41586-024-08328-6)).

**Example.** A generated dataset might simulate "advertising spend → website visits → purchases", with "season" affecting both visits and purchases. Another might look nothing like any business process. That diversity is intentional: the model must learn to cope with many kinds of structure.

**In practice.** Because SCMs contain cause-and-effect chains, irrelevant variables and noise, a model trained on them learns behaviours that suit real tables: ignoring useless columns, handling interactions, and expressing uncertainty when data is ambiguous.

---

## 5. TabPFN v1 (ICLR 2023): the proof of concept

**The basics.** The first TabPFN showed that a PFN could compete with tuned tree ensembles and AutoML on small classification problems ([Hollmann, Müller, Eggensperger & Hutter, ICLR 2023](https://arxiv.org/abs/2207.01848)).

**How it works.** Each *row* is one token. Training rows attend to each other, and test rows attend only to training rows. The prior "entails a large space of structural causal models with a preference for simple structures".

**Results.** On OpenML-CC18 datasets "that contain up to 1 000 training data points, up to 100 purely numerical features without missing values, and up to 10 classes", the paper reports that TabPFN "clearly outperforms boosted trees and performs on par with complex state-of-the-art AutoML systems with up to 230× speedup", rising to 5,700× on a GPU.

**In practice.** v1 was limited to small, purely numerical classification problems, but it established that learning-to-learn on synthetic data transfers to real tables.

---

## 6. TabPFN v2 (*Nature*, 2025): the breakthrough

**The basics.** TabPFN v2 extended the approach to regression, categorical features, missing values and datasets ten times larger, and was published in *Nature* ([Hollmann, Müller, Purucker, Krishnakumar, Körfer, Hoo, Schirrmeister & Hutter, 2025](https://doi.org/10.1038/s41586-024-08328-6)).

**How it works: two-way attention.** v2 gives **every cell its own representation** and alternates two kinds of attention. Each cell first attends to the other features in its row, then to the same feature in other rows. Test rows attend only to training rows, which allows the training-side computation to be cached.

<p align="center"><img src="../assets/two_way_attention.svg" alt="TabPFN v2 two-way attention over table cells" width="900"></p>

Per-cell representations make the model *equivariant* to column order (reordering columns reorders the output consistently) and let it treat each feature individually. That echoes the tree property of using one column at a time ([Chapter 01](../01_tabular_foundations/README.md)). The cost is compute: attention runs across both rows and columns.

| Aspect | As reported in the paper |
|---|---|
| Recommended scope | Datasets with **up to 10,000 samples and 500 features**; up to 10 classes |
| Pretraining data | Synthetic only. About 130 million generated datasets per model |
| Pretraining compute | Eight RTX 2080 GPUs for about two weeks |
| Headline result | "In 2.8 s, TabPFN outperforms an ensemble of the strongest baselines tuned for 4 h in a classification setting" |
| Stated limitations | Inference slower than optimized GBDTs; memory scales linearly with dataset size; performance beyond 10,000 × 500 needed further study |

**In practice.** v2 is the version most practitioners first encountered. Its weights carry a permissive attribution-based license, which still makes it relevant for commercial use ([Chapter 07 §6](../07_production_and_mlops_at_scale/README.md)).

### 6.1 Regression: predicting a distribution, not a number

**The basics.** Classification is natural for a transformer: output one probability per class. A continuous target needs a different output.

**How it works.** PFNs turn regression into classification over value ranges. The target range is cut into many buckets, and the network outputs one probability per bucket, the same way it would for classes. Müller et al. call this the **Riemann distribution**: its density is a bar chart, and the bucket boundaries are chosen so that each bucket has equal probability under the prior. They prove that such a distribution can approximate any well-behaved density to arbitrary precision ([Müller et al., 2022](https://arxiv.org/abs/2112.10510)). TabICLv2 takes a different route: it pretrains regression with quantile (pinball) loss, predicting several quantiles directly ([TabICL README](https://github.com/soda-inria/tabicl)).

**Example.** For a house in a mixed neighbourhood, a single-number model might predict €310,000. A distributional model can say "most likely between €260,000 and €380,000, with a long tail towards €450,000". That is far more useful for a lending decision.

**In practice.** Ask for the output you need: `TabPFNRegressor.predict(X, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])` or TabICL's `predict(X, output_type="quantiles", alphas=[...])`. Evaluate the intervals with coverage and pinball loss ([Chapter 06 §2.1](../06_evaluation_interpretability_and_tuning/README.md#21-regression-evaluating-predictive-distributions)).


---

## 7. After v2: scaling up (2025 – 2026)

**The basics.** Subsequent releases focused on larger datasets, faster inference and broader data types.

**How it works.** Three levers recur: better priors, architectures that reduce attention cost, and inference engineering such as caching and chunking.

| Release | Date | Size it targets, as stated by its authors | Main idea | Source |
|---|---|---|---|---|
| **TabICL** | Feb 2025, ICML 2025 | Pretrained on ≤60K rows; handles 500K "on affordable resources" | Compress each row into a fixed-size embedding first, then run ICL over row embeddings | [arXiv:2502.05564](https://arxiv.org/abs/2502.05564) |
| **Real-TabPFN** | Jul 2025 | TabPFN v2 scope | Continued pretraining on curated real datasets | [arXiv:2507.03971](https://arxiv.org/abs/2507.03971) |
| **TabPFN-2.5** | Nov 2025 | Up to 50,000 rows and 2,000 features ("20x increase in data cells") | Larger scope; distillation into MLPs or tree ensembles | [arXiv:2511.08667](https://arxiv.org/abs/2511.08667) |
| **TabICLv2** | Feb 2026, ICML 2026 | Generalizes "to million-scale datasets under 50 GB GPU memory" | New data generator, scalable softmax, Muon optimizer; fully open pipeline | [arXiv:2602.11139](https://arxiv.org/abs/2602.11139) |
| **TabPFN-3** | May 2026 | Up to 1M training rows on one H100 | Reduced KV cache, row chunking, test-time compute scaling | [arXiv:2605.13986](https://arxiv.org/abs/2605.13986) |
| **TabPFN-3.5** | Sep 2026 | Package README: up to 1,000,000 rows and 20,000 features | Non-i.i.d. data, text and images, high-cardinality categoricals, wide tables | [arXiv:2609.17895](https://arxiv.org/abs/2609.17895) |

> **Caution: "supports N rows" does not mean "best model at N rows."** Size limits are engineering guardrails. Whether a TFM beats a tuned GBDT at 500,000 rows on your data must be tested ([Chapter 06](../06_evaluation_interpretability_and_tuning/README.md)).

---

## 8. Using TabPFN and TabICL today

**The basics.** Both packages follow the scikit-learn API: `fit`, `predict`, `predict_proba`. Details below were verified against the [TabPFN repository](https://github.com/PriorLabs/TabPFN) and the [TabICL repository](https://github.com/soda-inria/tabicl) in November 2026.

```python
from tabpfn import TabPFNClassifier        # or: from tabicl import TabICLClassifier
clf = TabPFNClassifier()                    # default checkpoint (v3.5 as of Nov 2026)
clf.fit(X_train, y_train)                   # stores context; downloads weights on first use
proba = clf.predict_proba(X_test)           # the forward pass happens here
```

| Topic | TabPFN | TabICL |
|---|---|---|
| Install | `pip install tabpfn` (Python 3.10+) | `pip install tabicl` |
| First use | Browser login to accept the model license. CI uses the `TABPFN_TOKEN` environment variable | Weights download automatically from Hugging Face |
| Pin a model version | `TabPFNClassifier.create_default_for_version(ModelVersion.V2)` or env `TABPFN_MODEL_VERSION` | `checkpoint_version="..."` |
| Cache the context for repeated predictions | `fit_mode="fit_with_cache"` | `kv_cache=True` |
| CPU limits | Capped at 5,000 samples (v3+) or 1,000 (older); override with `TABPFN_ALLOW_CPU_LARGE_DATASET=true` | Runs on CPU; default v2 checkpoint pretrained on 300–48K rows and 2–100 columns |
| Exceeding pretraining limits | `ignore_pretraining_limits=True` removes the guardrail, but not the accuracy risk | README notes performance "can degrade when going much beyond 100 features" |
| Batching | Predicting one row per call is "almost 100 times slower" | Same principle: batch queries |
| Licenses | [Chapter 07 §6](../07_production_and_mlops_at_scale/README.md) | BSD-3-Clause |

---

## 9. Hands-on

```bash
python 02_tabpfn_and_in_context_learning/code/01_first_tfm.py            # TFM vs GBDT on a laptop CPU
python 02_tabpfn_and_in_context_learning/code/02_tabpfn_usage.py         # TabPFN API tour (license + GPU recommended)
python 02_tabpfn_and_in_context_learning/code/03_tiny_pfn_from_scratch.py  # build a PFN in about 150 lines
```

**`01_first_tfm.py`** runs the Chapter 01 split. Reference run (breast cancer, Apple M1 CPU):

| Model | ROC AUC | Log loss | ECE | Fit + predict |
|---|---|---|---|---|
| HistGBDT with early stopping | 0.9860 | 0.1493 | 0.0331 | 1.6 s |
| TabICL, default settings | **0.9969** | **0.0630** | **0.0201** | 7.8 s |

The largest difference is in log loss, which measures probability quality. That pattern is common for TFMs and is why [Chapter 06](../06_evaluation_interpretability_and_tuning/README.md) emphasizes proper scoring rules.

**`03_tiny_pfn_from_scratch.py`** makes the PFN idea concrete. It defines a toy prior (random small neural networks producing binary labels), pretrains a four-layer transformer on synthetic tasks only for about 2.5 minutes on a CPU, and then classifies 30 unseen datasets without any gradient steps. Reference results: TinyPFN 0.862 ± 0.045 mean accuracy, k-nearest neighbours 0.849 ± 0.038, logistic regression 0.816 ± 0.093. A faithful and readable re-implementation of the full TabPFN v2 architecture is [nanoTabPFN](https://github.com/automl/nanoTabPFN) ([Pfefferle et al., 2025](https://arxiv.org/abs/2511.03634)).

---

## Common Pitfalls

| Pitfall | Why it matters | Remedy |
|---|---|---|
| Assuming `predict` is cheap | `fit` is cheap; `predict` carries the computation, which grows with context size | Batch predictions and cache the context ([Ch. 05](../05_overcoming_scale_limits/README.md)) |
| Not pinning versions | The default checkpoint changes between package releases | Pin the package and the model version |
| Ignoring weight licenses | Some recent weights are non-commercial | Check before production ([Ch. 07 §6](../07_production_and_mlops_at_scale/README.md)) |
| Treating the fitted object as "just a model" | It contains your training data | Govern it as data ([Ch. 07 §5](../07_production_and_mlops_at_scale/README.md)) |

---

## Interview Questions

<details><summary><b>Q1. Explain a PFN in two sentences.</b></summary>

A PFN is a transformer trained on millions of synthetic datasets drawn from a prior, learning to predict held-out labels from the remaining labelled points. Minimizing this loss makes it approximate the Bayesian posterior predictive distribution for that prior, so at inference it performs approximate Bayesian prediction in a single forward pass (Müller et al., 2022).
</details>

<details><summary><b>Q2. Why may test rows attend to training rows but not to each other?</b></summary>

So that each prediction depends only on the training data, not on which other test rows share the batch. This keeps results independent of batch composition (up to floating-point effects) and allows the training-side computation to be cached and reused.
</details>

<details><summary><b>Q3. How does TabPFN v2's architecture differ from v1?</b></summary>

v1 represents each row as one token. v2 gives each cell its own representation and alternates attention across features within a row and across samples within a column. That makes it equivariant to column order and better at heterogeneous features, at higher computational cost.
</details>

<details><summary><b>Q4. Where does a TFM's inductive bias come from?</b></summary>

From its prior, the distribution of synthetic datasets used in pretraining. For TabPFN v2 that is a family of structural causal models with varied mechanisms, noise and missingness. Much of the progress since 2025 came from improving priors (Mitra, TabICLv2, LimiX-2) or adding real data (Real-TabPFN).
</details>

<details><summary><b>Q5. How does a PFN predict a continuous target?</b></summary>

It discretizes the target range into buckets and predicts a probability for each, forming a Riemann (bar-chart) distribution whose bucket boundaries have equal probability under the prior. That gives a full predictive distribution from which you can read the mean, median or quantiles. TabICLv2 instead predicts quantiles directly, using pinball loss.
</details>

<details><summary><b>Q6. "TabPFN v2 handles 50,000 rows." Is that correct?</b></summary>

No. The *Nature* paper targets up to 10,000 samples and 500 features. 50,000 rows and 2,000 features is the stated design range of TabPFN-2.5, and TabPFN-3 and 3.5 extend to 1,000,000 rows. Always name the version.
</details>

---

## Key References

- Vaswani et al., NeurIPS 2017: [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Müller et al., ICLR 2022: [arXiv:2112.10510](https://arxiv.org/abs/2112.10510)
- Hollmann et al., ICLR 2023: [arXiv:2207.01848](https://arxiv.org/abs/2207.01848)
- Hollmann et al., *Nature* 2025: [doi:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)
- Qu et al., ICML 2025 and ICML 2026: [arXiv:2502.05564](https://arxiv.org/abs/2502.05564), [arXiv:2602.11139](https://arxiv.org/abs/2602.11139)
- TabPFN-2.5, 3 and 3.5 technical reports: [arXiv:2511.08667](https://arxiv.org/abs/2511.08667), [arXiv:2605.13986](https://arxiv.org/abs/2605.13986), [arXiv:2609.17895](https://arxiv.org/abs/2609.17895)

**Next:** [Chapter 03: The Modern Tabular Landscape](../03_the_modern_tabular_landscape/README.md)
