# Chapter 10 · Production Problems Playbook: What Goes Wrong and How Teams Fix It

> **Summary**
> 1. Most production failures in tabular ML are **not modelling failures**. They come from data that differs between training and serving, features computed with future information, silent data errors, and evaluation metrics that do not reflect business value.
> 2. The fixes are well documented by teams that run machine learning at large scale: **shared feature definitions, point-in-time correct data, automated data validation, online experiments, label-free monitoring, and versioning of code, data and models together**.
> 3. Tabular foundation models change some of these problems. "Retraining" becomes a context refresh, the context itself becomes sensitive data, and inference cost replaces training cost as the main expense. Each problem below includes a TFM-specific note.

**Coverage.** Problems 1–11 apply to any tabular ML system. Problems 12 and 13 are specific to tabular foundation models.

**How to read this chapter.** Each problem follows the same structure: *Symptom* (what you observe), *Root cause* (why it happens), *How teams solve it* (practices described in published engineering write-ups and papers), *TFM note*, and *Sources*. Sources are peer-reviewed industry papers, engineering guides and technical write-ups from organizations that operate ML at scale. They are cited by title. The text describes practices, not organizations.

**Prerequisites:** [Chapter 07](../07_production_and_mlops_at_scale/README.md). **Reading time:** about 60 minutes.

---

## Overview

| # | Problem | One-line fix |
|---|---|---|
| 1 | [Training–serving skew](#1-trainingserving-skew) | Compute features once, with the same code, for training and serving; log served features |
| 2 | [Future information in training features](#2-future-information-in-training-features-point-in-time-leakage) | Point-in-time correct joins; time-based evaluation |
| 3 | [Silent data errors](#3-silent-data-errors) | Automated data validation before training and before serving |
| 4 | [Offline gains that do not move business metrics](#4-offline-gains-that-do-not-move-business-metrics) | Treat offline metrics as a health check; decide with online experiments |
| 5 | [Latency that costs revenue](#5-latency-that-costs-revenue) | Measure the cost of latency; cache, batch, simplify or distill |
| 6 | [Monitoring when labels arrive late or never](#6-monitoring-when-labels-arrive-late-or-never) | Monitor prediction distributions; join predictions to outcomes when they arrive |
| 7 | [Stale models](#7-stale-models) | Know freshness requirements; automate retraining or context refresh with gates |
| 8 | [Irreproducible models](#8-irreproducible-models) | Version code, data and model together; pin everything |
| 9 | [Hidden technical debt](#9-hidden-technical-debt-feedback-loops-entanglement-undeclared-consumers) | Explicit interfaces, ownership, and feedback-loop analysis |
| 10 | [Starting too complex](#10-starting-too-complex) | Simple first model, solid infrastructure, then iterate |
| 11 | [The gap between prototype and production](#11-the-gap-between-prototype-and-production) | Cross-functional ownership and staged deployment |
| 12 | [Silent model changes from upgrades](#12-silent-model-changes-from-upgrades-tfm-specific) | Pin package and model versions; golden-set tests in CI |
| 13 | [GPU cost, memory and cold-start surprises](#13-gpu-cost-memory-and-cold-start-surprises-tfm-specific) | Measure at production size; cache, batch, distill; warm up before traffic |

---

## 1. Training–serving skew

**Symptom.** A model that performed well offline performs worse in production, sometimes much worse, with no obvious error.

**Root cause.** The features the model sees in production are not computed the same way as the features it was trained on. Typical causes are: two separate implementations of the same feature (one in a batch SQL job, one in the online service), a lookup table that changed between training and serving, and different handling of missing values or units.

**Analogy.** A chef practises a recipe with metric measurements, but the restaurant kitchen uses imperial cups. The recipe is correct, but the dish comes out wrong.

**How teams solve it.**
- **One feature definition, used in both places.** A widely cited description of a large ML platform states the goal that "the same data generation/preparation process is used at both training time and prediction time". With its feature language, "the same expressions are applied at training time and at prediction time" (*Meet Michelangelo: Uber's Machine Learning Platform*).
- **Shared feature stores.** The same platform built "a feature store that allows teams to share, discover, and use a highly curated set of features", with precomputed online features served at low latency from the same pipelines used for training data.
- **Log what was actually served.** *Rules of Machine Learning* recommends saving the set of features used at serving time and logging them for later training (Rule #29), re-using "code between your training pipeline and your serving pipeline whenever possible" (Rule #32), and to "Measure Training/Serving Skew" (Rule #37).

**TFM note.** A TFM's context *is* training data, so skew can also appear between the **context** and the **query rows**. Apply the same encoder, the same column order and the same units to both. The serving example in [Chapter 07](../07_production_and_mlops_at_scale/code/02_serve_fastapi.py) enforces column order for this reason.

**Sources.** Hermann & Del Balso, *Meet Michelangelo: Uber's Machine Learning Platform* (2017); Zinkevich, *Rules of Machine Learning*.

---

## 2. Future information in training features (point-in-time leakage)

**Symptom.** Offline accuracy is excellent, often suspiciously so, and production accuracy is far lower.

**Root cause.** When historical training data is assembled, each feature must be computed as it was **at the moment the prediction would have been made**. Joining against the *current* value of a feature table, for example today's account balance for a loan decided last year, lets future information leak into training.

**Example.** A churn model uses "number of support tickets". If the training join counts tickets up to today rather than up to each customer's prediction date, it includes the angry tickets customers filed *after* deciding to leave.

**How teams solve it.**
- **Point-in-time joins.** Feature stores implement joins that, for each training row's timestamp, select the latest feature value *at or before* that timestamp (see the open-source Feast documentation, *Point-in-time joins*).
- **Time-based evaluation.** *Rules of Machine Learning*, Rule #33: "If you produce a model based on the data until January 5th, test the model on the data from January 6th and after."
- **Beware of mutable tables.** Rule #31: "Beware that if you join data from a table at training and serving time, the data in the table may change."

**TFM note.** For a TFM, every context row must be point-in-time correct relative to the queries it will serve. For forecasting-style uses, the context must contain only rows that would have been available at prediction time ([Chapter 04](../04_data_engineering_and_preprocessing/README.md)).

**Sources.** Feast, *Point-in-time joins*; Zinkevich, *Rules of Machine Learning*; Kaufman et al., *Leakage in data mining* (ACM TKDD, 2012).

---

## 3. Silent data errors

**Symptom.** Predictions degrade gradually, or suddenly for one segment, and nothing in the system raises an error. Typical culprits are an upstream schema change, a column that started arriving empty, a unit change, or a new category value.

**Root cause.** ML systems fail softly. A missing column often becomes a default value rather than an exception, so the model keeps producing plausible-looking outputs.

**Analogy.** A smoke detector with a dead battery. Everything seems quiet, which is exactly the problem.

**How teams solve it.**
- **Automated data validation as a pipeline stage.** A peer-reviewed description of a production validation system reports that it is "deployed in production as an integral part of TFX", used by hundreds of product teams to monitor "several petabytes of production data a day". It covers single-batch validation against an expected schema, inter-batch validation (for example consecutive days, or training versus serving data), and empirical validation of model behaviour (*Data Validation for Machine Learning*, MLSys 2019).
- **Check before you ship.** *Rules of Machine Learning*: "Detect problems before exporting models" (Rule #9) and "Watch for silent failures" (Rule #10).
- **Test rubrics.** *The ML Test Score* (IEEE Big Data 2017) gives a checklist covering data, model, infrastructure and monitoring tests.

**TFM note.** A TFM reads its context at every prediction, so a corrupted context snapshot affects **every** prediction immediately. Validate a new context snapshot with the same checks as a training dataset *before* promoting it, and validate request payloads at the API boundary.

**Sources.** Breck et al., *Data Validation for Machine Learning* (MLSys 2019); Breck et al., *The ML Test Score* (2017); Zinkevich, *Rules of Machine Learning*.

---

## 4. Offline gains that do not move business metrics

**Symptom.** A new model improves AUC or RMSE offline, but an A/B test shows no business improvement, or even a loss.

**Root cause.** Offline metrics are proxies. They may ignore which predictions actually affect decisions, saturate once a model is good enough, or reward behaviour (such as clicks) that does not lead to the business outcome (such as purchases).

**Evidence.** A peer-reviewed study of about 150 customer-facing models at a large travel platform compared offline performance gains with business gains measured in randomized controlled trials. Across 23 comparisons (46 models) the authors found "a lack of correlation" (Pearson −0.1), and stressed that the lack of correlation is "between offline performance gain and business value gain". Their conclusion: "Offline model performance metrics are only a health check" (Bernardi et al., *150 Successful Machine Learning Models: 6 Lessons Learned at Booking.com*, KDD 2019).

**How teams solve it.**
- Define the **business metric first**, then choose offline metrics that are plausible proxies for it.
- Make **randomized online experiments** the decision mechanism for launches.
- Evaluate decision-level outcomes offline when possible, such as expected profit at the operating threshold.

**TFM note.** TFMs often improve probability quality (log loss) more than ranking (AUC). That helps only if decisions use the probabilities. A telecom churn study found that a TFM with good ranking lost 15.7% of attainable campaign profit until its probabilities were recalibrated ([Chapter 09](../09_industry_applications/README.md); [Polas, 2026](https://arxiv.org/abs/2611.12942)).

**Sources.** Bernardi, Mavridis & Estevez, KDD 2019.

---

## 5. Latency that costs revenue

**Symptom.** A more accurate model ships, and business metrics fall.

**Root cause.** Slower responses degrade user experience. The cost of latency can outweigh the accuracy gain.

**Evidence.** In the same KDD 2019 study, a controlled experiment showed that "an increase of about 30% in latency costs more than 0.5% in conversion rate". To keep models fast, the authors describe distributed model replicas that scale horizontally, an in-house prediction engine tuned for linear models, sparse models with fewer parameters, and "precomputation and caching" of predictions.

**How teams solve it.**
- **Measure the cost of latency** in your product with an experiment, as above.
- **Precompute** predictions for small or slowly changing input spaces; **cache** frequent ones.
- **Batch** requests to use hardware efficiently.
- **Prefer smaller models** when accuracy differences are small.

**TFM note.** TFMs move the cost from training to **inference**, so latency is the central risk. The standard remedies are a cached context (KV cache), micro-batching, scoring in batch jobs, and **distillation** into a GBDT or MLP for real-time paths ([Chapter 07](../07_production_and_mlops_at_scale/README.md)).

**Sources.** Bernardi et al., KDD 2019.

---

## 6. Monitoring when labels arrive late or never

**Symptom.** You cannot tell whether the model still works, because true outcomes arrive weeks later (loan default, churn) or only for some predictions (outcomes observed only when the user acts).

**Root cause.** Classic accuracy monitoring needs labels.

**How teams solve it.**
- **Monitor the distribution of predictions.** The KDD 2019 study describes *Response Distribution Analysis*: inspecting histograms of a classifier's output scores. Their heuristics include: "Smooth bimodal distributions with one clear stable point are signs of a model that successfully distinguishes two classes", and a difference in distributions between training and serving "may indicate concept drift, feature drift, bias in the training set, or other forms of training-serving skew". The authors report that it "allows us to detect defects in the models very early."
- **Join predictions to outcomes when they arrive.** The large-scale platform described in *Meet Michelangelo* logs a share of predictions and joins them to "the observed outcomes (or labels) generated by the data pipeline", producing "ongoing, live measurements of model accuracy".
- **Statistical shift tests.** Simple two-sample tests on inputs and model outputs are strong baselines for shift detection (*Failing Loudly*, NeurIPS 2019).

**TFM note.** [Chapter 07's drift monitor](../07_production_and_mlops_at_scale/code/03_drift_monitor.py) implements feature-level and prediction-level tests. In our example, shifted features that carried little weight in the model did **not** move the prediction distribution. That is why prediction-level monitoring is a useful complement to feature-level alarms.

**Sources.** Bernardi et al., KDD 2019; Hermann & Del Balso, 2017; Rabanser et al., NeurIPS 2019.

---

## 7. Stale models

**Symptom.** Performance decays slowly over weeks or months as customer behaviour, prices or products change.

**Root cause.** The world drifts away from the training data. Retraining is manual, infrequent or risky.

**How teams solve it.**
- **Know your freshness requirement.** *Rules of Machine Learning*, Rule #8: "Know the freshness requirements of your system."
- **Automate the pipeline, not just the model.** Cloud architecture guidance on MLOps describes maturity levels that progress from manual training to automated **continuous training**, with automated data and model validation before deployment (*MLOps: Continuous delivery and automation pipelines in machine learning*).
- **Continuous delivery for ML.** Practitioner guidance defines CD4ML as delivering ML applications "in small and safe increments that can be reproduced and reliably released at any time" (*Continuous Delivery for Machine Learning*).

**TFM note.** For a TFM, freshness is usually achieved by a **context refresh**: no gradient training, so updates are fast and cheap. But a context refresh is still a model change, and needs the same validation gates, shadow testing and rollback ([Chapter 07 §4](../07_production_and_mlops_at_scale/README.md)).

**Sources.** Zinkevich, *Rules of Machine Learning*; Cloud Architecture Center, *MLOps: Continuous delivery and automation pipelines in machine learning*; Sato, Wider & Windheuser, *Continuous Delivery for Machine Learning* (2019).

---

## 8. Irreproducible models

**Symptom.** Nobody can recreate the model that made a disputed decision last quarter, or a "retrained" model behaves differently for no known reason.

**Root cause.** An ML system changes along **three axes**: code, data and model. Versioning only the code is not enough.

**How teams solve it.**
- **Version all three axes together.** CD4ML describes pipelines that manage "the promotion of artifacts across all three axis: code, model, and data", using data-versioning tools that store checksums of large files alongside code commits.
- **Velocity, Validation, Versioning.** An interview study of 18 ML engineers identified "three variables that govern success for a production ML deployment: Velocity, Validation, and Versioning" (Shankar et al., 2022).

**TFM note.** A TFM prediction is fully determined by **(weights version, context snapshot, inference configuration)**. Pin the package version and model version, hash the context snapshot, and store all three with each release. Note that small numerical differences can occur with batch composition unless inference runs in float64 ([Chapter 07 §1](../07_production_and_mlops_at_scale/README.md)).

**Sources.** Sato, Wider & Windheuser (2019); Shankar et al., *Operationalizing Machine Learning: An Interview Study* (2022).

---

## 9. Hidden technical debt: feedback loops, entanglement, undeclared consumers

**Symptom.** Changing one feature or model has unexpected effects elsewhere, or a model's own predictions start shaping the data it is retrained on.

**Root cause.** *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015) catalogues ML-specific risks, including **entanglement** ("changing anything changes everything"), **hidden feedback loops**, **undeclared consumers** of model outputs, and complex data dependencies.

**Example.** A fraud model blocks transactions it scores as risky, so blocked transactions never receive a true label. Retraining on the surviving data teaches the model that those patterns are rare.

**How teams solve it.**
- **Explicit interfaces and ownership** for model outputs, so every consumer is known.
- **Hold-out or exploration traffic** that is not acted on, to collect unbiased labels. The large-scale platform above can "optionally hold back a percentage of the predictions".
- *Rules of Machine Learning*, Rule #36: "Avoid feedback loops with positional features."

**TFM note.** Feedback loops apply directly to the context. If the context is refreshed from data filtered by the model's own decisions, the TFM conditions on a biased sample. Keep a randomized hold-out stream to build unbiased context snapshots.

**Sources.** Sculley et al., NeurIPS 2015; Hermann & Del Balso, 2017; Zinkevich, *Rules of Machine Learning*.

---

## 10. Starting too complex

**Symptom.** Months pass building a sophisticated model before anything ships, and the first launch reveals data or integration problems that would have been visible with any model.

**How teams solve it.** *Rules of Machine Learning* opens with "Don't be afraid to launch a product without machine learning" (Rule #1) and "Keep the first model simple and get the infrastructure right" (Rule #4).

**TFM note.** This is where TFMs fit well. A TFM with default settings is a strong *first* model that takes minutes to build, so teams can spend early effort on data pipelines, monitoring and decision logic. Plan the serving path (batch, cached online, or distilled) at the start, because inference cost is the TFM's main constraint.

**Sources.** Zinkevich, *Rules of Machine Learning*.

---

## 11. The gap between prototype and production

**Symptom.** Models work in notebooks but stall before deployment, or degrade soon after.

**Root cause.** A survey of published case studies organizes deployment challenges across the ML workflow: data management, model learning, verification, deployment, and cross-cutting issues such as ethics, law and end-user trust (Paleyes, Urma & Lawrence, *ACM Computing Surveys*, 2022). The interview study above describes MLOps as a continual loop of data collection, experimentation, staged evaluation and monitoring (Shankar et al., 2022).

**How teams solve it.**
- **Cross-functional teams** that own a model from data to monitoring. CD4ML defines itself as an approach "in which a cross-functional team produces machine learning applications".
- **Staged deployment**: offline evaluation, shadow mode, canary, full rollout, each with explicit exit criteria ([Chapter 09 §8](../09_industry_applications/README.md#8-a-practical-adoption-roadmap)).
- **Iterate quickly with small experiments.** The KDD 2019 study describes "a fast cycle of developing hypotheses, building minimum models to test them in experiments, and using the results to keep iterating."

**Sources.** Paleyes et al. (2022); Shankar et al. (2022); Sato et al. (2019); Bernardi et al. (2019).

---

## 12. Silent model changes from upgrades (TFM-specific)

**Symptom.** After a routine dependency upgrade, predictions shift slightly or noticeably. No code changed, and no error was raised.

**Root cause.** TFM packages ship several checkpoints and pick a *default*. In November 2026 the TabPFN package offered v2, v2.5, v2.6, v3, v3.5 and v3.5-fast, with v3.5 as the default ([TabPFN README](https://github.com/PriorLabs/TabPFN)). Upgrading the package without pinning the model version can therefore swap the model itself, and with it the licence terms. Preprocessing defaults can change between releases too.

**Analogy.** A recipe that says "use the house sauce". When the kitchen changes its house sauce, every dish changes, even though the recipe did not.

**How teams solve it.**
- **Pin both the package and the model version.** TabPFN: `TabPFNClassifier.create_default_for_version(ModelVersion.V2)` or the `TABPFN_MODEL_VERSION` environment variable. TabICL: `checkpoint_version`. Store weight checksums with the release.
- **Golden-set regression tests in CI.** Compare predictions on a frozen input set with the last approved release before merging any dependency upgrade ([Chapter 07 §7](../07_production_and_mlops_at_scale/README.md#7-testing-a-release)).
- **Re-run the licence check** whenever the model version changes ([Chapter 07 §6](../07_production_and_mlops_at_scale/README.md#6-license-register-snapshot-november-2026-verify-before-use)).

**Sources.** TabPFN README (model versions and version selection); Shankar et al. (2022) on versioning as a success factor.

---

## 13. GPU cost, memory and cold-start surprises (TFM-specific)

**Symptom.** A model that was fast in a notebook is slow or runs out of memory in production. New instances take a long time before serving their first request, or the GPU bill is much higher than planned.

**Root cause.** TFMs move compute from training to **inference**, and that compute grows with context size ([Chapter 05 §1](../05_overcoming_scale_limits/README.md#1-where-the-cost-comes-from)). Notebook tests typically use small contexts, one request at a time, and a warm process. Production uses the full context, concurrent traffic and freshly started instances, which must load weights and process the context before serving.

**How teams solve it.**
- **Measure at production size.** Benchmark latency percentiles and peak memory with the real context size and request batch sizes, after warm-up.
- **Cache and batch.** A KV cache moves context processing to start-up; in this handbook's measurement it cut per-batch latency about 21-fold ([Chapter 05 §1.1](../05_overcoming_scale_limits/README.md#11-the-kv-cache)). Micro-batching amortizes each forward pass across requests. The TabPFN README notes per-row prediction is "almost 100 times slower" than batched prediction.
- **Warm up before traffic.** Use readiness probes, so instances receive traffic only after weights are loaded and the context is processed ([Chapter 07 §2.1](../07_production_and_mlops_at_scale/README.md#21-an-online-service-pattern-b)).
- **Shrink or move the work.** Lower-precision caches, fewer ensemble members, smaller contexts via retrieval or subsampling, batch scoring instead of online serving, or a distilled CPU student ([Chapter 07 §3](../07_production_and_mlops_at_scale/README.md#3-distillation)).
- **Precompute where possible.** The KDD 2019 study above describes "precomputation and caching" of predictions to control latency. The same applies to TFM scores for slowly changing inputs.

**Sources.** TabPFN README; Bernardi et al., KDD 2019.

---

## Quick Diagnostic Checklist

Use this when a production model underperforms:

1. Are served features computed by the same code as training features? (Problem 1)
2. Were training features joined as of each prediction's timestamp? (Problem 2)
3. Did any upstream schema, unit or category set change recently? (Problem 3)
4. Does the offline metric reflect the decision actually made? (Problem 4)
5. Did latency change? (Problem 5)
6. Has the prediction distribution shifted? (Problem 6)
7. When was the model or context last refreshed, and is that within the freshness requirement? (Problem 7)
8. Can you reproduce the exact model or context that made the decision? (Problem 8)
9. Do the model's own decisions shape its training data or context? (Problem 9)
10. Did a dependency upgrade change the model version or preprocessing? (Problem 12)
11. Were latency and memory measured at production context size, under concurrency, after warm-up? (Problem 13)

---

## Interview Questions

<details><summary>[Mid] <b>Q1. What is training–serving skew and how do you prevent it?</b></summary>

A mismatch between how features are computed at training time and at serving time. Prevent it by computing features with one shared definition (feature store or shared code), logging served features for training, validating that training and serving distributions match, and measuring skew continuously.
</details>

<details><summary>[Mid] <b>Q2. Why might a model with better offline AUC fail an A/B test?</b></summary>

Offline metrics are proxies. They can saturate, ignore which predictions drive decisions, or reward behaviour that does not create business value. A large industry study found no correlation between offline gains and business gains across 23 comparisons. Use offline metrics as a health check and online experiments for decisions.
</details>

<details><summary>[Senior] <b>Q3. Labels arrive 90 days after prediction. How do you monitor the model?</b></summary>

Monitor input distributions and the prediction-score distribution (Response Distribution Analysis), with alerts on shifts. Monitor data quality at the API. Join predictions to outcomes as labels arrive and track delayed accuracy and calibration by cohort. Where possible, use early proxy outcomes, and keep a hold-out stream for unbiased labels.
</details>

<details><summary>[Senior] <b>Q4. Which production problems change when you replace a GBDT with a TFM?</b></summary>

Retraining becomes context refresh (fast, but still gated like a release). The context becomes sensitive, versioned data that can be poisoned. Inference latency and GPU cost become the main constraints, so caching, batching and distillation matter more. Reproducibility depends on pinning weights, context and configuration. Training–serving skew now includes context-versus-query consistency.
</details>

---

## References for This Chapter

Peer-reviewed and preprint sources are listed in [REFERENCES.md](../REFERENCES.md). Industry engineering sources used in this chapter:

| Source | Type | Link |
|---|---|---|
| Bernardi, Mavridis & Estevez. *150 Successful Machine Learning Models: 6 Lessons Learned at Booking.com.* KDD 2019 | Peer-reviewed industry paper | [doi:10.1145/3292500.3330744](https://doi.org/10.1145/3292500.3330744) |
| Breck, Polyzotis, Roy, Whang & Zinkevich. *Data Validation for Machine Learning.* MLSys (SysML) 2019 | Peer-reviewed industry paper | [proceedings](https://proceedings.mlsys.org/paper_files/paper/2019/hash/928f1160e52192e3e0017fb63ab65391-Abstract.html) |
| Hermann & Del Balso. *Meet Michelangelo: Uber's Machine Learning Platform.* 2017 | Engineering blog | [link](https://www.uber.com/blog/michelangelo-machine-learning-platform/) |
| Zinkevich. *Rules of Machine Learning: Best Practices for ML Engineering.* | Engineering guide | [link](https://developers.google.com/machine-learning/guides/rules-of-ml) |
| *MLOps: Continuous delivery and automation pipelines in machine learning.* Cloud Architecture Center | Engineering guide | [link](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) |
| Sato, Wider & Windheuser. *Continuous Delivery for Machine Learning.* 2019 | Practitioner article | [link](https://martinfowler.com/articles/cd4ml.html) |
| Feast documentation. *Point-in-time joins.* | Open-source documentation | [link](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) |
| Shankar, Garcia, Hellerstein & Parameswaran. *Operationalizing Machine Learning: An Interview Study.* 2022 | Preprint | [arXiv:2209.09125](https://arxiv.org/abs/2209.09125) |
| Paleyes, Urma & Lawrence. *Challenges in Deploying Machine Learning: A Survey of Case Studies.* ACM Computing Surveys, 2022 | Peer-reviewed | [doi:10.1145/3533378](https://doi.org/10.1145/3533378) |
| Sculley et al. *Hidden Technical Debt in Machine Learning Systems.* NeurIPS 2015 | Peer-reviewed | [proceedings](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) |

**Next:** [Chapter 08: Interview Prep](../08_interview_prep/README.md)
