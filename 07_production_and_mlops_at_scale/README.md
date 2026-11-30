# Chapter 07 · Production and MLOps at Scale

> **Summary**
> 1. In production, a TFM "model" consists of **three artifacts**: pretrained weights, a **context snapshot** (your training data) and the inference code and configuration. Version all three. The same three always produce the same predictions.
> 2. Choose a serving pattern by latency budget: **batch scoring**, an **online GPU service with a cached context**, or a **distilled student model** for sub-millisecond CPU serving.
> 3. TFMs bring new operational risks. The context *is* training data (privacy), context rows can be **poisoned**, and **weight licenses** vary. Treat these as first-class concerns.

**Prerequisites:** Chapters [02](../02_tabpfn_and_in_context_learning/README.md), [05](../05_overcoming_scale_limits/README.md) and [06](../06_evaluation_interpretability_and_tuning/README.md). **Reading time:** about 90 minutes. For failure modes seen in real organizations and how teams address them, see [Chapter 10](../10_production_problems_playbook/README.md).

<p align="center"><img src="../assets/production_architecture.svg" alt="Production architecture for tabular foundation models" width="900"></p>

---

## 1. What you are deploying

**The basics.** A GBDT is deployed as one artifact: a trained model file. A TFM's behaviour depends on three things together.

**How it works.**

| Artifact | Changes when | How to version it |
|---|---|---|
| **Weights** | A new checkpoint is released, or the package's default changes | Pin the package version **and** the model version (`TABPFN_MODEL_VERSION`; TabICL `checkpoint_version`); record a checksum |
| **Context snapshot** | New labelled data arrives | Immutable snapshots with a content hash |
| **Code and configuration** | Preprocessing or inference settings change | Git, configuration files, container image digests |

**Example.** A pharmacist's advice depends on their training (weights), the patient's file in front of them (context) and the pharmacy's dispensing rules (configuration). To audit a past decision you need all three as they were on that day.

**In practice.**
- **"Retraining" usually means refreshing the context.** There is no gradient descent, so updates are fast, but *every data change is a model change*. Gate context updates with the same validation as a model release.
- **Reproducibility tolerance.** TabPFN's documentation notes that only `torch.float64` makes a row's prediction exactly independent of the other rows in its batch. Otherwise probabilities can vary by about 1e-6 (float32) or 1e-3 (autocast). Write regression tests with matching tolerances.
- **Offline or air-gapped environments.** TabPFN supports pre-downloading weights and pointing `model_path` or `TABPFN_MODEL_CACHE_DIR` at them (keep the original file names). Headless license acceptance uses `TABPFN_TOKEN`. TabICL accepts `model_path` and `allow_auto_download=False`.

---

## 2. Serving patterns

**The basics.** A serving pattern is how predictions reach the systems that use them. The right pattern follows from the latency requirement and the request volume.

| Pattern | Typical latency | Hardware | When to use | Notes |
|---|---|---|---|---|
| **A. Batch scoring** | Minutes to hours per job | GPU job | Nightly risk scores, lead lists | Simplest; maximize batch size; cache the context once per job |
| **B. Online TFM service** | Tens to hundreds of milliseconds per batch, depending on hardware and context size | GPU, or CPU for small contexts | Moderate request rates where accuracy dominates | Fit once at start-up, KV cache, micro-batching, warm-up before traffic |
| **C. Distilled student** | Microseconds to milliseconds per row | CPU | High request rates, strict latency targets, edge devices, regulated decisions | Validate fidelity to the TFM; explain with TreeSHAP |
| **D. Hosted API** | Network-bound | Vendor-managed | No in-house GPUs; prototyping | Data leaves your infrastructure: check data-processing terms |
| **E. Hybrid** | Mixed | Both | Student for most traffic, TFM for uncertain cases | Route by the student's confidence or by business value |

### 2.1 An online service (Pattern B)

**How it works.** [`code/02_serve_fastapi.py`](code/02_serve_fastapi.py) is a minimal service that:
- fits the TFM **once at start-up** from a versioned context, then warms it up;
- accepts **batches** of rows (the TabPFN README notes per-row prediction is "almost 100 times slower");
- enforces the training column order and rejects malformed requests;
- returns a **model card** (package version, context hash) with every response, so each prediction is traceable.

```bash
pip install fastapi uvicorn httpx
python 07_production_and_mlops_at_scale/code/02_serve_fastapi.py     # self-test
```

**Scaling considerations.**
- **Micro-batching:** collect requests for a few milliseconds and run one forward pass. A small queueing delay buys a large throughput gain.
- **One model per GPU worker**, to avoid duplicating weights and caches.
- **Memory:** caching the context trades memory for speed. TabPFN can store its KV cache in int8 or fp8 (`kv_cache_precision`) or in host memory (`kv_cache_on_host`).
- **Cold starts:** loading weights and fitting a large context can take seconds or more. Use readiness probes, and route traffic only when `/health` reports ready.
- **Persisted state:** TabPFN's `save_fitted_tabpfn_model` stores the fitted state without the large weights. **That state contains your training data.**

---

## 3. Distillation

**The basics.** Distillation trains a small *student* model to imitate a large *teacher*. The student learns from the teacher's soft probabilities, which carry more information than hard labels: "70% positive" says more than "positive" ([Hinton, Vinyals & Dean, 2015](https://arxiv.org/abs/1503.02531)).

**How it works.** The TabPFN-2.5 report introduces "a new distillation engine that converts TabPFN-2.5 into a compact MLP or tree ensemble, preserving most of its accuracy while delivering orders-of-magnitude lower latency" ([Grinsztajn et al., 2025](https://arxiv.org/abs/2511.08667)). A vendor-neutral recipe, implemented in [`code/01_distill_to_gbdt.py`](code/01_distill_to_gbdt.py):
1. **Teacher:** the TFM with the full context.
2. **Transfer set:** the training rows plus synthetic rows near them (small random perturbations). More inputs reveal more of the teacher's decision function.
3. **Student:** a GBDT regressor fitted to the teacher's **log-odds**.
4. **Validation:** report *fidelity* (agreement with the teacher) and *accuracy* (against true labels), and compare with a GBDT trained directly on the labels.

**Example.** Reference run (Apple M1 CPU, synthetic data, 2,000 training rows):

| Model | Test AUC | Milliseconds per row (batched) |
|---|---|---|
| TabICL teacher | **0.9774** | 2.69 |
| GBDT student, distilled with 2× perturbed copies | 0.9572 | **0.021** (about 130× faster) |
| GBDT trained directly on labels | 0.9542 | about 0.02 |

Teacher–student agreement was 0.922. This simple student is much faster but recovers only a small part of the teacher's advantage over the direct GBDT. Production distillation engines use larger, better-designed transfer sets and student architectures. **Measure the gap on your own data** before replacing the teacher, and if distillation does not beat the direct GBDT, ship the simpler model.

---

## 4. Monitoring

**The basics.** Monitoring detects when a deployed model stops behaving as expected. With TFMs, monitoring also governs when to refresh the context.

| Signal | What it detects | How |
|---|---|---|
| **Input drift** | Population shift; upstream pipeline changes | Per-feature two-sample tests (Kolmogorov–Smirnov, χ²) with multiple-testing correction; the population stability index (PSI) as an industry-conventional summary |
| **Prediction drift** | Shifts that matter to the model | Tests on the distribution of predicted probabilities. Simple univariate tests and black-box detection on model outputs are strong baselines ([Rabanser et al., NeurIPS 2019](https://arxiv.org/abs/1810.11953)) |
| **Performance with delayed labels** | Real degradation | Log loss, AUC and calibration on labelled feedback, by segment |
| **Data quality** | Missing values, new categories, out-of-range values | Schema checks at the API boundary |
| **System health** | Latency percentiles, GPU memory, out-of-memory errors, cold starts | Standard application monitoring |

**Example.** [`code/03_drift_monitor.py`](code/03_drift_monitor.py) shifts two features. Both are flagged by the per-feature tests (KS statistics 0.347 and 0.112), but the prediction distribution barely moves (KS 0.019). The shifted features carry little weight in the model. Feature-level alarms alone would overstate the impact, and prediction-level monitoring alone would miss an upstream data change, which is why both are needed.

**Context refresh policy.**
1. Trigger refreshes on a schedule or on **confirmed** degradation, not on drift alone. Drift does not always mean degradation.
2. Build the candidate snapshot, run the release evaluation suite ([Ch. 06](../06_evaluation_interpretability_and_tuning/README.md)), then shadow-test and canary before promoting.
3. Use a time window or sampling policy that matches what validation simulated ([Ch. 04](../04_data_engineering_and_preprocessing/README.md)).

---

## 5. Security, privacy and compliance

**The basics.** The context is raw training data that the model reads at every prediction. That raises data-protection and integrity concerns GBDT deployments do not have.

| Risk | Why it is specific to TFMs | Mitigation |
|---|---|---|
| **The context is training data** | Fitted objects and caches contain raw rows | Encrypt at rest; apply dataset-level access control; retention and deletion policies apply to the context |
| **Context poisoning** | Inserted rows steer predictions at inference. A 2026 preprint found backdoor context poisoning gave "strong targeted control" over TabPFN-2.5 and TabICL with little change in clean accuracy ([Nassiri et al., 2026](https://arxiv.org/abs/2611.29627)) | Restrict write access to the context; record provenance; check new rows for anomalies; canary-evaluate before promotion |
| **Third-party APIs** | Hosted inference sends rows to the provider | Review data-processing agreements and data residency; prefer local inference for sensitive data |
| **Licenses** | Several recent weights are non-commercial | Maintain a license register (§6) |
| **Explainability obligations** | Explanations depend on the context | Version explanations with the context; consider an explainable distilled student |

General ML systems guidance still applies: [*Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015)](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) and [*The ML Test Score* (IEEE Big Data 2017)](https://doi.org/10.1109/BigData.2017.8258038). [Chapter 10](../10_production_problems_playbook/README.md) discusses both in detail.

---

## 6. License register (snapshot, November 2026; verify before use)

| Artifact | License as published | Commercial use |
|---|---|---|
| `tabpfn` package code | Apache-2.0 | Yes |
| TabPFN **v2** weights | Custom license (Apache-2.0 plus an attribution requirement) | Yes, with attribution |
| TabPFN **2.5, 2.6, 3, 3.5, 3.5-Fast** weights | Non-commercial | **No**, unless you obtain a commercial license from the vendor |
| TabICL and TabICLv2 (code and weights) | BSD-3-Clause | Yes |
| Mitra-v2 (weights and code) | Apache-2.0 (per the technical report) | Yes |
| LimiX-16M and LimiX-2M | Apache-2.0 (per the technical report) | Yes; check the model card |
| Kumo Tabular | Weights OpenMDW-1.1; pretraining code Apache-2.0 (per the technical report) | Read the OpenMDW terms |

Sources: [TabPFN README](https://github.com/PriorLabs/TabPFN), [TabICL license](https://github.com/soda-inria/tabicl), [Mitra-v2](https://arxiv.org/abs/2609.04540), [LimiX](https://arxiv.org/abs/2509.03505), [Kumo Tabular](https://arxiv.org/abs/2611.23001). *This is not legal advice.*

---

## 7. Testing a release

**The basics.** Conventional software tests check that code does what it should. ML release tests also check that the *model* behaves as it should. [*The ML Test Score* (Breck et al., 2017)](https://doi.org/10.1109/BigData.2017.8258038) gives a rubric covering data, model, infrastructure and monitoring tests.

**How it works.** [`tests/test_tfm_release.py`](tests/test_tfm_release.py) is a pytest suite with five release tests that suit TFMs:

| Test | Property | Why it matters for a TFM |
|---|---|---|
| Determinism | The same inputs twice give the same outputs | Reproducibility and auditability |
| Batch independence | A row's prediction does not depend on which rows share its batch | Test rows attend only to the context, so this should hold up to numerics |
| Context-order robustness | Shuffling context rows barely changes predictions | TFMs are designed to be invariant to row order; a large change signals a bug |
| Quality gate | Hold-out performance stays above an agreed floor | Blocks releases that regress |
| Golden set | Predictions on a frozen input set match the last approved release | Catches silent changes from package or checkpoint upgrades ([Chapter 10, Problem 12](../10_production_problems_playbook/README.md#12-silent-model-changes-from-upgrades-tfm-specific)) |

**Example.** On the breast-cancer data with TabICL (M1 CPU), predicting rows alone vs. in a batch differed by at most 1.8 × 10⁻⁷, and shuffling the 398 context rows changed predictions by at most 4 × 10⁻⁶. All five tests pass with tolerances of 10⁻⁶ (determinism) and 10⁻³ (batch, order and golden set).

```bash
pip install pytest
pytest -q 07_production_and_mlops_at_scale/tests      # first run records the golden set
```

**In practice.** Agree on tolerances with the model owners and write them down. The golden file is machine- and release-specific, so record it in your release pipeline rather than in source control.

---

## 8. Rolling out safely

**The basics.** A rollout strategy limits the damage a bad release can do. Each stage exposes the new model to more real traffic, with a way back.

| Stage | What happens | What you learn |
|---|---|---|
| **Shadow** | The new model scores live traffic, but its outputs are logged and not used | Real latency, memory and prediction distributions, with no user impact |
| **Canary** | A small share of traffic is served by the new model, with automatic rollback on alarms | Operational safety under real load |
| **A/B test** | Traffic is randomly split between old and new, and business metrics are compared | Causal effect on the business metric ([Kohavi et al., 2009](https://doi.org/10.1007/s10618-008-0114-1)) |
| **Full rollout** | All traffic moves; the old version stays deployable for fast rollback | — |

**Example.** A context refresh for a churn model runs in shadow for a week. The prediction-score distribution matches the current model's, and p99 latency is unchanged. It then serves 5% of traffic as a canary for two days, and finally runs a two-week A/B test on retention-campaign profit before full rollout.

**In practice.** Treat a context refresh exactly like a model release. Offline gains often do not translate into business gains, which is why the A/B stage exists ([Chapter 10, Problem 4](../10_production_problems_playbook/README.md#4-offline-gains-that-do-not-move-business-metrics)).

---

## 9. Production readiness checklist

- [ ] Package and model versions pinned; weight checksums recorded
- [ ] Context snapshot immutable, hashed and access-controlled, with documented provenance
- [ ] Validation split matches production (time, group), and releases are gated on it
- [ ] The TFM beats a tuned GBDT by a margin that justifies its cost
- [ ] Latency percentiles (p95, p99) measured at production batch sizes after warm-up
- [ ] GPU memory headroom measured at maximum context and batch size
- [ ] Calibration checked; conformal or threshold policy documented where decisions use probabilities
- [ ] Drift and performance monitoring live; context-refresh runbook written
- [ ] License register approved for every artifact
- [ ] A fallback path (GBDT or distilled student) exists for when the GPU service is unavailable
- [ ] Explanations reproducible for a given combination of weights, context and code
- [ ] Release tests pass (determinism, batch independence, context order, quality gate, golden set)
- [ ] Rollout plan defined: shadow, canary with automatic rollback, A/B test on the business metric

---

## Interview Questions (System Design)

<details><summary><b>Q1. Design a credit-scoring service using a TFM with p99 latency under 20 ms at 2,000 requests per second.</b></summary>

A transformer pass over a large context at that rate and latency is expensive and fragile. Distill the TFM into a GBDT or MLP student served on CPUs, with TreeSHAP for adverse-action explanations. Run the teacher in batch to re-distill whenever the context is refreshed, validating fidelity and accuracy each time. Optionally route low-confidence cases asynchronously to the TFM. Version weights, context snapshot and student together, and confirm the license allows commercial use of the teacher's weights.
</details>

<details><summary><b>Q2. How does "retraining" differ for a TFM?</b></summary>

It is usually a context refresh: new rows replace or extend the snapshot, with no gradient updates unless you fine-tune. Updates are fast and cheap, but every data change is a model change, so it needs the same evaluation gates, shadow testing and rollback as any model release.
</details>

<details><summary><b>Q3. What new security risks do TFMs introduce?</b></summary>

The fitted model contains raw training data (privacy, retention, deletion requests). Anyone who can write to the context can poison predictions without touching the weights. Hosted inference sends data to third parties. Mitigate with access control and provenance for the context, anomaly checks, canary evaluation, and local inference for sensitive data.
</details>

<details><summary><b>Q4. Which tests would you add to a TFM release pipeline?</b></summary>

Determinism; batch independence (a row's prediction should not depend on its batch mates); robustness to context row order; a quality gate on a frozen hold-out set; and a golden-set comparison with the last approved release to catch silent changes from package or checkpoint upgrades. Plus standard data and schema tests from the ML Test Score rubric.
</details>

<details><summary><b>Q5. Explain shadow, canary and A/B deployment, and when you need each.</b></summary>

Shadow runs the new model on live traffic without using its outputs, which reveals latency, memory and distribution problems safely. A canary serves a small share of traffic with automatic rollback, which tests operational safety. An A/B test randomly splits traffic to measure the causal business effect. Use all three for model or context changes that affect decisions, because offline gains often fail to translate online.
</details>

<details><summary><b>Q6. Your TFM service runs out of GPU memory at peak load. What do you try?</b></summary>

Cap rows per request and micro-batch; chunk test rows (`TABPFN_MAX_BATCHED_TEST_ROWS`); lower the KV-cache precision or move it to host memory; reduce `n_estimators`; use a faster checkpoint; shrink the context (stratified subsample or retrieval); scale out with one model per worker; fall back to a distilled student.
</details>

---

**Next:** [Chapter 09: Industry Applications](../09_industry_applications/README.md) · [Chapter 10: Production Problems Playbook](../10_production_problems_playbook/README.md)
