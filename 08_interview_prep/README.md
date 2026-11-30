# Chapter 08 · Interview Prep: Tabular ML and Foundation Models

> **Summary**
> 1. This chapter has **46 questions with model answers**, graded from junior to staff level, plus **4 coding exercises** that map to scripts in this repository.
> 2. Each answer is short enough to say aloud in about a minute. It links to the chapter that covers the topic in depth.
> 3. Senior questions include **likely follow-ups**, because interviewers probe the second and third layer of an answer.

**How to use this chapter.** Read the question, answer aloud *before* expanding the model answer, then compare. On a second pass, answer the follow-ups.

**Levels:** **[Junior]** entry level and new graduates · **[Mid]** data scientists and ML engineers with a few years of experience · **[Senior]** senior and staff engineers (design and judgement).

---

## How to structure an answer

**Conceptual questions: definition → mechanism → trade-off → example.**
State what the thing is in one sentence, explain how it works, name when it fails or what it costs, and give a concrete case. For example, for "What is a KV cache?": *definition* (stored attention keys and values for the context), *mechanism* (test rows attend only to the context, so its keys and values can be reused), *trade-off* (much faster repeated predictions, at a large memory cost), *example* (TabPFN `fit_mode="fit_with_cache"`).

**System-design questions: requirements → constraints → design → evaluation → operations → risks.**

| Step | Questions to settle | Tabular-FM specifics |
|---|---|---|
| Requirements | What decision does the prediction drive? What metric reflects business value? | Probabilities or rankings? Is calibration needed? |
| Constraints | Data size, latency (p99), throughput, hardware, budget, regulation | Context size vs. checkpoint limits; GPU availability; weight licenses |
| Design | Features, model, serving pattern | TFM vs. GBDT vs. distilled student; batch vs. online |
| Evaluation | Split that mimics production; offline metric; online experiment | Group or time splits; proper scoring rules |
| Operations | Versioning, monitoring, retraining | Weights + context + config; context-refresh policy |
| Risks | Failure modes and mitigations | Context poisoning, privacy of the context, version drift |

---

## Part A · Tabular ML foundations

<details><summary>[Junior] <b>A1. Why do tree ensembles work so well on tabular data?</b></summary>

Their inductive bias matches tabular structure. Grinsztajn et al. (2022) identified three properties: trees ignore uninformative features, split on one column at a time (respecting each column's meaning), and represent irregular, non-smooth functions easily. They are also fast on CPUs, handle missing values natively and need little preprocessing. See [Chapter 01 §2](../01_tabular_foundations/README.md#2-inductive-bias-why-trees-dominated).
</details>

<details><summary>[Junior] <b>A2. What is the difference between bagging and boosting?</b></summary>

Bagging, as in random forests, trains independent high-variance models on bootstrap samples and averages them, which mainly reduces variance. Boosting trains models sequentially, each fitted to the errors (the negative gradients of the loss) of the ensemble so far, which mainly reduces bias. Boosting needs a learning rate and early stopping to avoid overfitting.
</details>

<details><summary>[Junior] <b>A3. How does CatBoost handle categorical features without leakage?</b></summary>

With ordered target statistics. Each row's category encoding uses only the targets of rows that come *before* it in a random permutation, and ordered boosting applies the same idea to gradient estimates. This avoids the leakage of naive target encoding, where a row's own label influences its encoding (Prokhorenkova et al., NeurIPS 2018).
</details>

<details><summary>[Mid] <b>A4. What are GOSS and EFB in LightGBM?</b></summary>

GOSS (Gradient-based One-Side Sampling) keeps all rows with large gradients and randomly samples rows with small gradients, reweighting them to keep estimates unbiased. EFB (Exclusive Feature Bundling) merges sparse features that are rarely non-zero at the same time into one feature. Both speed up training with little loss of accuracy (Ke et al., NeurIPS 2017).
</details>

<details><summary>[Mid] <b>A5. What are pseudo-residuals in gradient boosting?</b></summary>

The negative gradient of the loss with respect to the current prediction, evaluated at each training row. Each new tree is fitted to them. For squared error they equal ordinary residuals; for log loss they equal the label minus the predicted probability (Friedman, 2001). See [Chapter 01 §3](../01_tabular_foundations/README.md#3-gradient-boosting).
</details>

<details><summary>[Mid] <b>A6. Name three deep tabular architectures and the idea behind each.</b></summary>

FT-Transformer turns each feature into a token and applies a Transformer. TabR adds a learned nearest-neighbour retrieval module to a feed-forward network. TabM makes one MLP behave like an ensemble of MLPs with mostly shared weights. Others: RealMLP (strong defaults), ModernNCA (modernized neighbourhood components analysis), TabNet (sequential feature attention). See [Chapter 01 §4](../01_tabular_foundations/README.md#4-deep-learning-for-tables-before-foundation-models).
</details>

<details><summary>[Mid] <b>A7. Why do numerical feature embeddings help tabular neural networks?</b></summary>

Mapping each scalar to a vector with piecewise-linear or periodic functions lets the network represent sharp changes in a single feature, similar to a tree split. That narrows the "irregular functions" gap between networks and trees (Gorishniy et al., NeurIPS 2022).
</details>

---

## Part B · In-context learning and PFNs

<details><summary>[Junior] <b>B1. What is a tabular foundation model?</b></summary>

A model pretrained once on a very large number of (usually synthetic) datasets that predicts on a new table without training. You pass the labelled rows as context and the unlabelled rows as queries, and it returns predictions in one forward pass. Examples: TabPFN, TabICL, Mitra, LimiX, Kumo Tabular. See [Chapter 02](../02_tabpfn_and_in_context_learning/README.md).
</details>

<details><summary>[Junior] <b>B2. What does <code>fit()</code> do for TabPFN?</b></summary>

It does not run gradient descent. It validates and preprocesses the data and stores it as the context, optionally precomputing the attention cache (`fit_mode="fit_with_cache"`). The main computation happens in `predict`.
</details>

<details><summary>[Junior] <b>B3. How does attention work, and what does it cost?</b></summary>

Each element produces a query, a key and a value. Its output is a weighted average of all values, weighted by how well its query matches each key. Comparing every element with every other costs time proportional to the square of the number of elements, which is why context size dominates TFM cost. See [Chapter 02 §1](../02_tabpfn_and_in_context_learning/README.md#1-attention-the-one-mechanism-you-need).
</details>

<details><summary>[Mid] <b>B4. What is a Prior-Data Fitted Network, and why does it approximate Bayesian inference?</b></summary>

A PFN is trained on datasets sampled from a prior over data-generating mechanisms, learning to predict a held-out label from the rest of the dataset with cross-entropy loss. Müller et al. (ICLR 2022) show that minimizing this loss is equivalent to minimizing the expected KL divergence to the true posterior predictive distribution under the prior. So at inference the network performs approximate Bayesian prediction in one forward pass. See [Chapter 02 §3](../02_tabpfn_and_in_context_learning/README.md#3-prior-data-fitted-networks-the-theory).
</details>

<details><summary>[Mid] <b>B5. What prior does TabPFN v2 use?</b></summary>

Structural causal models. Random directed graphs whose edges apply small neural networks, discretization, decision-tree rules or noise, followed by post-processing such as warping, quantization and missing values. The paper reports about 130 million synthetic datasets per model (Hollmann et al., *Nature* 2025).
</details>

<details><summary>[Mid] <b>B6. Describe TabPFN v2's attention.</b></summary>

Each cell has its own representation. Layers alternate attention across features within a row and across samples within a column. Test rows attend only to training rows. This makes the model equivariant to column order and lets the training-side computation be cached.
</details>

<details><summary>[Mid] <b>B7. How does a TFM predict a continuous target?</b></summary>

PFNs discretize the target range into buckets and predict a probability for each bucket, which gives a full predictive distribution rather than a single number. Müller et al. call this the *Riemann distribution*, with bucket boundaries chosen so each bucket has equal probability under the prior. From that distribution you can read a mean, median or quantiles (TabPFN: `output_type="quantiles"`). TabICLv2 instead pretrains regression with quantile (pinball) loss. See [Chapter 02 §6.1](../02_tabpfn_and_in_context_learning/README.md#61-regression-predicting-a-distribution-not-a-number).
</details>

<details><summary>[Mid] <b>B8. How does TabICL scale better than TabPFN v2?</b></summary>

It works in two stages. Column-then-row attention first compresses each row into a fixed-size embedding, then a transformer performs in-context learning over the row embeddings, so the expensive step no longer multiplies by the number of features. TabICL was pretrained on up to 60K rows and handles 500K (ICML 2025).
</details>

<details><summary>[Senior] <b>B9. "TFMs are just kNN with attention." Do you agree?</b></summary>

Partly. Query-to-context attention is a learned, soft, data-dependent weighting of neighbours, and retrieval models such as TabR and LoCalPFN make the link explicit. But TFMs also learn feature transformations, interactions and calibrated uncertainty across many layers, guided by a prior, and they outperform kNN by wide margins. A fair summary is a *learned* nonparametric learner: a meta-learned algorithm rather than a fixed one.

*Likely follow-ups:* Where would plain kNN beat a TFM? (Very large, low-dimensional data with a good metric, where speed matters.) How would you test the claim? (Compare against kNN with a tuned metric; inspect attention weights against nearest-neighbour rankings.)
</details>

<details><summary>[Senior] <b>B10. Why is the prior often more important than the architecture?</b></summary>

A PFN approximates the posterior *under its prior*. If real datasets look unlike anything the prior generates, the model has no reason to do well on them. Much of the 2025–2026 progress came from better priors and data engines (Mitra's prior mixtures, TabICLv2's generator, LimiX-2's varied causal models) and from real-data continued pretraining (Real-TabPFN).

*Likely follow-ups:* What are the risks of pretraining on real data? (Benchmark contamination, privacy, limited diversity.) How would you diagnose a prior mismatch on your data? (A TFM that underperforms a tuned GBDT by a wide margin under a correct split; fine-tuning recovers much of the gap.)
</details>

---

## Part C · Landscape and benchmarks

<details><summary>[Junior] <b>C1. Name four tabular foundation models and one distinguishing fact about each.</b></summary>

TabPFN-3.5: up to 1M rows; non-commercial weights. TabICLv2: fully open under BSD-3, including pretraining code. Mitra-v2: 77M parameters, Apache-2.0. LimiX-2: models the joint distribution p(x, y | context). Kumo Tabular: three sizes, and reports first place on eight benchmarks. See [Chapter 03](../03_the_modern_tabular_landscape/README.md).
</details>

<details><summary>[Mid] <b>C2. What is TabArena, and how does it rank models?</b></summary>

A living, maintained benchmark (NeurIPS 2025 D&B) with curated datasets, maintained model implementations and a public leaderboard based on Elo ratings. It reports default, tuned and tuned-plus-ensembled configurations separately, because the tuning budget changes rankings.
</details>

<details><summary>[Mid] <b>C3. What does a 100-point Elo gap mean?</b></summary>

Under the standard Elo formula, the higher-rated model is expected to win about 64% of pairwise comparisons. It describes relative strength across datasets, not the size of the accuracy gap on any one dataset.
</details>

<details><summary>[Mid] <b>C4. Where do TFMs still lose?</b></summary>

BeyondArena (NeurIPS 2026 D&B) found that trees and trained deep models still dominate on grouped data and on large data, beyond about 100,000 rows for current open-source TFMs. TFMs also lose when latency or cost rules out GPU inference.
</details>

<details><summary>[Senior] <b>C5. A vendor claims +200 Elo on TabArena. What do you check?</b></summary>

Baseline versions and configurations (default vs. tuned vs. ensembled), time budget, live leaderboard vs. self-run evaluation, subsets (size, task type), confidence intervals, test-time compute such as "Thinking" modes, contamination for models trained on real data, latency and cost, and license. See [Chapter 03 §5](../03_the_modern_tabular_landscape/README.md#5-reading-leaderboards-critically).

*Likely follow-up:* How would you validate the claim for your own use case? (Run both models under your production split and metric, at your data size, with your latency budget.)
</details>

---

## Part D · Data, evaluation and interpretability

<details><summary>[Junior] <b>D1. Name three kinds of leakage.</b></summary>

Target leakage (features only known after the outcome), preprocessing leakage (encoders or feature selection fitted on all data before cross-validation), and temporal or group leakage (a random split on time-ordered or entity-grouped data). Specific to TFMs: context leakage, where evaluation rows end up in the context. See [Chapter 04 §2](../04_data_engineering_and_preprocessing/README.md#2-leakage).
</details>

<details><summary>[Junior] <b>D2. What are MCAR, MAR and MNAR?</b></summary>

Rubin's (1976) classes of missing data. Missing completely at random (MCAR): missingness is unrelated to any value. Missing at random (MAR): it depends only on observed values. Missing not at random (MNAR): it depends on the missing value itself, such as high earners declining to report income. Under MNAR, the fact that a value is missing can itself be predictive, so keep a missing-indicator, but make sure it is available at prediction time. See [Chapter 04 §6](../04_data_engineering_and_preprocessing/README.md#6-missing-values).
</details>

<details><summary>[Mid] <b>D3. Why can a random split flatter a TFM on grouped data?</b></summary>

A TFM attends to the context. If rows from the same entity appear in both context and test, it can recognize the entity instead of generalizing. In this repository's demo the optimism was +0.19 AUC for TabICL versus +0.15 for a GBDT. Use GroupKFold.
</details>

<details><summary>[Mid] <b>D4. How does class imbalance affect a TFM, and what do you do about it?</b></summary>

The class ratio in the context acts like a prior: rebalancing the context shifts the predicted probabilities. Keep the natural ratio when you need calibrated probabilities, and tune the decision threshold for the business cost instead. If you must rebalance or subsample, correct the probabilities back to the true base rate (Saerens et al., 2002) or recalibrate on held-out data.
</details>

<details><summary>[Mid] <b>D5. What is ECE, and what are its weaknesses?</b></summary>

Expected calibration error is the weighted average gap between confidence and accuracy across confidence bins. It depends on the binning, top-label ECE ignores the other classes, and it can be gamed: always predicting the base rate is calibrated but useless. Pair it with a proper scoring rule such as log loss or the Brier score.
</details>

<details><summary>[Mid] <b>D6. Explain split conformal prediction and its guarantee.</b></summary>

Score a held-out calibration set with a nonconformity score, such as 1 − p̂(true class), take the ⌈(n+1)(1−α)⌉/n quantile q̂, and output every class whose score is at most q̂. If calibration and test data are exchangeable, the set contains the true label with probability at least 1−α, on average over cases. See [Chapter 06 §3](../06_evaluation_interpretability_and_tuning/README.md#3-conformal-prediction).
</details>

<details><summary>[Mid] <b>D7. How do you compare five models over thirty datasets?</b></summary>

Repeated cross-validation per dataset with a proper metric. Then rank models per dataset and aggregate with a Friedman test and post-hoc tests (Demšar, JMLR 2006), or with Elo or normalized scores plus bootstrap confidence intervals, as TabArena does. Give each model the same tuning budget, or report it.
</details>

<details><summary>[Mid] <b>D8. How do you evaluate a regression model's uncertainty?</b></summary>

Check *coverage* (the fraction of true values inside a nominal 90% interval should be close to 90%) and *sharpness* (narrower intervals are better at equal coverage). Use pinball loss for individual quantiles and CRPS for full predictive distributions; both are proper scoring rules. See [Chapter 06 §2.1](../06_evaluation_interpretability_and_tuning/README.md#21-regression-evaluating-predictive-distributions).
</details>

<details><summary>[Senior] <b>D9. Why is interpreting a TFM different from interpreting a GBDT?</b></summary>

A TFM's function depends on its context: change the rows and the attributions can change with identical weights. TreeSHAP's exact, fast attributions do not apply, so you use model-agnostic SHAP or permutation methods (expensive) or vendor tooling. In regulated settings, distilling to a GBDT and explaining it with TreeSHAP can be easier to defend, provided fidelity is validated.

*Likely follow-up:* What goes wrong with permutation importance on correlated features? (Shuffling one creates unrealistic rows, forcing the model to extrapolate; importance is split or misattributed, as shown by Hooker et al., 2021.)
</details>

---

## Part E · Scale and production

<details><summary>[Mid] <b>E1. Which dimension makes TFM inference expensive?</b></summary>

The number of context (training) rows. Context self-attention grows roughly with its square, and per-cell models repeat it for each feature. Queries attend only to the context (linear) and can reuse the KV cache. See [Chapter 05 §1](../05_overcoming_scale_limits/README.md#1-where-the-cost-comes-from).
</details>

<details><summary>[Mid] <b>E2. What is a KV cache, and when should you use it?</b></summary>

The stored attention keys and values of the context. Because test rows attend only to the context, these can be computed once and reused for every later prediction on the same context. Use it when you call `predict` repeatedly on a fixed context, as in an online service. It costs substantial memory, which grows with context size and model depth (TabPFN `fit_mode="fit_with_cache"`, TabICL `kv_cache=True`).
</details>

<details><summary>[Mid] <b>E3. List ways to use a TFM with more rows than it supports.</b></summary>

A scale-ready checkpoint (TabPFN-3/3.5, TabICLv2, Kumo Tabular); a stratified subsample-ensemble; kNN-retrieved local contexts (LoCalPFN); context compression (TuneTables); fine-tuning; distillation. Always compare against a tuned GBDT at the same size.
</details>

<details><summary>[Mid] <b>E4. When would you fine-tune a TFM rather than use it in context?</b></summary>

When you have enough data that in-context use leaves accuracy on the table (typically beyond the checkpoint's comfortable context size), when your data differs systematically from the prior, and when you can afford to own a trained model: versioning, revalidation and overfitting checks. Fine-tuned ICL transformers can form more complex decision boundaries (den Breejen et al., 2024). See [Chapter 05 §2.1](../05_overcoming_scale_limits/README.md#21-more-rows-than-the-model-handles-comfortably).
</details>

<details><summary>[Mid] <b>E5. How do you check that a distilled student is good enough?</b></summary>

Measure *fidelity* (agreement with the teacher, overall and by segment) and *accuracy* (against true labels), and compare with a model of the student's type trained directly on the labels. If distillation does not beat the direct model, ship the simpler one. Re-validate after every context refresh of the teacher. See [Chapter 07 §3](../07_production_and_mlops_at_scale/README.md#3-distillation).
</details>

<details><summary>[Senior] <b>E6. Design real-time fraud scoring at 5,000 requests per second with p99 under 10 ms.</b></summary>

Do not put a large-context transformer on that path. Distill the TFM teacher into a GBDT or MLP student on CPUs, validated for fidelity and accuracy. Run the teacher in batch for context refresh, re-distillation and second-opinion review of flagged cases. Use a feature store with point-in-time correctness. Monitor input drift, prediction drift and delayed-label performance. Version weights, context and student together. Restrict write access to the context (poisoning risk). Confirm the license allows commercial use. See [Chapter 07](../07_production_and_mlops_at_scale/README.md).

*Likely follow-ups:* Blocked transactions never receive labels. How do you avoid a feedback loop? (Hold out a small randomized share of traffic for unbiased labels; see [Chapter 10, Problem 9](../10_production_problems_playbook/README.md#9-hidden-technical-debt-feedback-loops-entanglement-undeclared-consumers).) How do you roll out a new student? (Shadow, then canary with automatic rollback.)
</details>

<details><summary>[Senior] <b>E7. What does "retraining" mean for a TFM, and how do you govern it?</b></summary>

Usually a context refresh: a new data snapshot with no gradient updates. Govern it like a model release, with the same evaluation suite, shadow and canary stages, rollback, an immutable hashed snapshot, provenance and access control. Trigger it on a schedule or on confirmed degradation, not on drift alone.
</details>

<details><summary>[Senior] <b>E8. What new risks does a TFM introduce in production?</b></summary>

The fitted artifact contains raw training data (privacy, retention, deletion requests). Context poisoning can steer predictions without touching the weights. Hosted APIs send data to third parties. Weight licenses vary; TabPFN 2.5 and later are non-commercial. Predictions vary slightly with batch composition unless inference runs in float64. A package upgrade can silently change the default checkpoint.
</details>

<details><summary>[Senior] <b>E9. When would you not use a TFM?</b></summary>

On very large data where a tuned GBDT is as accurate and far cheaper; under hard latency or CPU-only constraints without a validated distilled student; on grouped or temporal data where validation shows no gain; when licenses are incompatible; and when the team lacks GPU operations capacity and the gain does not justify the cost.
</details>

---

## Part F · Industry and production practice

<details><summary>[Mid] <b>F1. What is training–serving skew, and how do you prevent it?</b></summary>

A mismatch between how features are computed in training and in serving. Prevent it with one shared feature definition (feature store or shared code), by logging the features actually served and training on them, and by measuring the skew continuously. With TFMs, also keep the context and the query rows on the same encoding, units and column order. See [Chapter 10, Problem 1](../10_production_problems_playbook/README.md#1-trainingserving-skew).
</details>

<details><summary>[Mid] <b>F2. What is a point-in-time join?</b></summary>

When building historical training data, each row is joined with feature values *as they were at that row's timestamp*, not today's values. This prevents future information from leaking into training. See [Chapter 10, Problem 2](../10_production_problems_playbook/README.md#2-future-information-in-training-features-point-in-time-leakage).
</details>

<details><summary>[Senior] <b>F3. Offline AUC improved, but the A/B test was flat. Why might that be?</b></summary>

Offline metrics are proxies: they can saturate, ignore which predictions actually drive decisions, or reward behaviour that does not create value. Latency may also have increased. A study of about 150 production models found no correlation between offline gains and business gains across 23 comparisons (Bernardi et al., KDD 2019). Use offline metrics as a health check and online experiments for launch decisions. See [Chapter 10, Problem 4](../10_production_problems_playbook/README.md#4-offline-gains-that-do-not-move-business-metrics).
</details>

<details><summary>[Senior] <b>F4. Labels arrive 90 days after prediction. How do you monitor the model?</b></summary>

Monitor input distributions and the distribution of prediction scores, with alerts on shifts. Validate data quality at the API boundary. Join predictions to outcomes as labels arrive, and track delayed accuracy and calibration by cohort. Use early proxy outcomes where they exist, and keep a hold-out stream for unbiased labels. See [Chapter 10, Problem 6](../10_production_problems_playbook/README.md#6-monitoring-when-labels-arrive-late-or-never).
</details>

<details><summary>[Senior] <b>F5. Where would a TFM add value in a product, and where would it not?</b></summary>

Value: small or new datasets, many separate small datasets (per region, tenant or machine type), fast prototyping, decisions that use probabilities, and experimentation loops. Little value: large stable datasets where a tuned GBDT matches it at lower cost, strict latency paths without distillation, and domains where an established, regulated model (such as an actuarial GLM) already performs well. See [Chapter 09](../09_industry_applications/README.md).
</details>

<details><summary>[Senior] <b>F6. A package upgrade changed your model's predictions. What happened, and how do you prevent it?</b></summary>

The default checkpoint or preprocessing probably changed with the package version. TFM packages ship several model versions and select a default, so an unpinned upgrade can silently switch models. Pin both the package version and the model version, record weight checksums, and run a golden-set regression test in CI before any upgrade. See [Chapter 10, Problem 12](../10_production_problems_playbook/README.md#12-silent-model-changes-from-upgrades-tfm-specific).
</details>

---

## Coding exercises

Each exercise has a reference implementation in this repository. Try it first, then compare.

| # | Task | What it tests | Reference |
|---|---|---|---|
| 1 | Implement expected calibration error for binary and multiclass predictions | Binning, top-label confidence | [`common/utils.py`](../common/utils.py) |
| 2 | Implement split conformal prediction for a classifier and verify the coverage | Quantile correction, exchangeability | [`06/.../02_calibration_and_conformal.py`](../06_evaluation_interpretability_and_tuning/code/02_calibration_and_conformal.py) |
| 3 | Write a scikit-learn-compatible wrapper that bags any classifier over stratified subsamples, handling members that miss a class | Estimator API, class alignment | [`05/.../02_subsample_ensemble.py`](../05_overcoming_scale_limits/code/02_subsample_ensemble.py) |
| 4 | Show, with a synthetic dataset, how target encoding fitted before cross-validation creates fake signal | Leakage, pipelines | [`04/.../01_leakage_demo.py`](../04_data_engineering_and_preprocessing/code/01_leakage_demo.py) |

---

## Rapid-fire facts

| Question | Answer |
|---|---|
| What does PFN stand for? | Prior-Data Fitted Network |
| Where was TabPFN v2 published? | *Nature* 637, 319–326 (January 2025) |
| TabPFN v2's recommended scope | Up to 10,000 samples, 500 features, 10 classes |
| TabPFN-2.5's design range | Up to 50,000 rows and 2,000 features |
| TabPFN-3.5's package limits | Up to 1,000,000 rows and 20,000 features |
| TabICL venues | ICML 2025; TabICLv2 at ICML 2026 |
| TabArena venue | NeurIPS 2025 Datasets & Benchmarks (spotlight) |
| PFN regression output | Riemann (bucketed) distribution |
| Proper scoring rules | Log loss, Brier score, pinball loss, CRPS |
| Fast repeated TabPFN prediction | `fit_mode="fit_with_cache"` |
| Exact batch-independence in TabPFN | `inference_precision=torch.float64` |

---

## A one-week study plan

| Day | Read and run | Practise |
|---|---|---|
| 1 | Chapter 01 and its two scripts | Part A aloud |
| 2 | Chapter 02 and `03_tiny_pfn_from_scratch.py` | Part B |
| 3 | Chapter 03; the TabArena and BeyondArena abstracts | Part C |
| 4 | Chapter 04 and its three scripts | Part D1–D4, coding exercise 4 |
| 5 | Chapter 06 and its scripts | Part D5–D9, coding exercises 1–2 |
| 6 | Chapters 05, 07 and 10 | Part E and F, coding exercise 3 |
| 7 | Mock system design | E6 and the Chapter 07 design question, 30 minutes each, using the six-step structure above |
