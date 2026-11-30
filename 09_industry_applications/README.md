# Chapter 09 · Industry Applications: How Tabular Foundation Models Are Used in Practice

> **Summary**
> 1. Organizations adopt TFMs mainly where **labelled data is scarce, expensive or new**: early-stage products, rare events, specialist domains, and settings with many small, separate datasets.
> 2. In products, TFMs usually appear in one of six roles: a **strong default model**, a **member of an AutoML ensemble**, a **hosted prediction API**, a **teacher for a distilled production model**, a **surrogate model for experimentation**, or a **utility** for imputation, anomaly detection and synthetic data.
> 3. Published applied studies show a consistent pattern. TFMs win clearly in low-data regimes. Gains shrink against **tuned** baselines and on larger data. Probability calibration and inference cost must be checked case by case.

This chapter deliberately avoids naming companies. It describes *patterns* of use, and supports each pattern with peer-reviewed or preprint studies from the relevant domain. Where a study reports a result, the result is stated as the authors report it.

**Prerequisites:** Chapters [02](../02_tabpfn_and_in_context_learning/README.md), [06](../06_evaluation_interpretability_and_tuning/README.md), [07](../07_production_and_mlops_at_scale/README.md). **Reading time:** about 70 minutes.

---

## 1. Why industry is interested

**The basics.** Most commercial machine learning still runs on tables: customer records, transactions, sensor logs, claims, lab results, inventory. For these problems, the dominant cost is rarely compute. It is **people's time** and **the time it takes to collect enough labelled data**.

| Business pain | How a TFM helps | Analogy |
|---|---|---|
| A new product line has only a few hundred labelled outcomes | Strong accuracy from small data, no tuning cycle | An experienced consultant who has seen thousands of businesses gives a sound opinion after reading one short file |
| Data science teams spend weeks tuning models per use case | A sensible model in minutes with defaults | A ready-made reference design instead of drafting every blueprint from scratch |
| Hundreds of small, separate datasets (per region, per client, per machine) | One pretrained model serves them all; each dataset is simply a new context | One interpreter who handles many languages, instead of hiring a new translator for every language |
| Decisions need probabilities, not just labels | TFMs are trained to produce predictive distributions | A weather forecast that says "70% chance of rain" rather than only "rain" |
| Fast iteration in experimentation loops | No retraining between iterations; just update the context | Updating a spreadsheet input rather than rebuilding the spreadsheet |

**In practice.** The interest is economic, not academic: a TFM reduces the *time to a good model*, and the *number of models* a team has to build and maintain. Both claims can be tested on your own data with the scripts in §5.

---

## 2. Six product roles for TFMs

### 2.1 The strong default model

**Pattern.** The TFM becomes the first model a team runs on any new tabular problem. If it is good enough and the latency budget allows, it ships. If not, it sets the bar that more specialized models must clear.

**Why it works.** A TFM with default settings is often competitive with a tuned GBDT on small and medium data ([Ch. 03](../03_the_modern_tabular_landscape/README.md)), so the first baseline is already strong.

**Example.** A team must estimate which warranty claims are likely fraudulent, with 2,000 historical labelled claims. A TFM produces a validated model on day one. The team spends its time on data quality and decision thresholds rather than hyperparameter search.

### 2.2 A member of an AutoML ensemble

**Pattern.** Open-source and commercial AutoML systems add TFMs to their list of candidate models. The ensemble then uses the TFM where it helps and down-weights it where it does not.

**Evidence.** The TabPFN-2.5 report compares against an AutoML configuration "that even includes the previous TabPFNv2" ([Grinsztajn et al., 2025](https://arxiv.org/abs/2511.08667)). TabArena found that ensembles *across* model families advance the state of the art ([Erickson et al., 2025](https://arxiv.org/abs/2506.16791)).

**Analogy.** A hiring panel. Adding a strong specialist to the panel improves decisions even if they do not chair every meeting.

### 2.3 A hosted prediction API

**Pattern.** The vendor runs the model on GPUs and customers send rows over an API. This removes the need for in-house GPU operations, at the cost of sending data to a third party. Some of the strongest configurations, including test-time-compute ("Thinking") variants, are offered *only* through APIs ([TabPFN-3 report](https://arxiv.org/abs/2605.13986); [TabPFN-3.5 report](https://arxiv.org/abs/2609.17895)).

**Analogy.** Using a specialist laboratory instead of building one: you send samples and receive results, but your samples leave the building.

**What to check.** Data-processing agreements, data residency, latency over the network, and whether the API model version can be pinned ([Ch. 07](../07_production_and_mlops_at_scale/README.md)).

### 2.4 Teacher for a distilled production model

**Pattern.** The TFM is used *offline* to label a large transfer set, and a small GBDT or MLP "student" is trained to imitate it. The student is what runs in production, on CPUs, at very low latency.

**Evidence.** TabPFN-2.5 introduced "a new distillation engine that converts TabPFN-2.5 into a compact MLP or tree ensemble, preserving most of its accuracy while delivering orders-of-magnitude lower latency" ([Grinsztajn et al., 2025](https://arxiv.org/abs/2511.08667)).

**Analogy.** A senior expert writes a detailed playbook, and front-line staff follow the playbook in real time. The expert is consulted again when the playbook needs revising.

**Typical use.** Real-time scoring where latency budgets are in single-digit milliseconds, such as payment risk checks or online recommendations with tabular features.

### 2.5 Surrogate model for experimentation and optimization

**Pattern.** In R&D settings (materials, chemistry, manufacturing processes), each experiment is expensive. A surrogate model predicts outcomes of untried settings, and an optimization loop picks the next experiment. TFMs are attractive surrogates because they need no retraining or kernel design between iterations, and they produce uncertainty estimates.

**Evidence.** In materials-discovery benchmarks, TabPFN and TabICL used "out of the box" were "highly competitive surrogate models … without task-specific training for active learning or GP kernel selection" ([Flöge et al., NeurIPS 2026 AI4Mat workshop](https://arxiv.org/abs/2611.12491)).

**Analogy.** A chef tasting a sauce and deciding what to adjust next. A good palate, the surrogate, means fewer expensive attempts.

### 2.6 Data utilities: imputation, anomaly detection, synthetic data

**Pattern.** Because some TFMs model the joint distribution of the table, not only the target, they can fill in missing values, flag unusual rows, or generate synthetic rows.

**Evidence.** LimiX models "structured data as a joint distribution over variables and missingness", covering classification, regression, imputation and data generation ([Zhang et al., 2025](https://arxiv.org/abs/2509.03505)). The official TabPFN extensions package includes unsupervised modules for "data generation, imputation, and outlier detection" ([tabpfn-extensions](https://github.com/PriorLabs/tabpfn-extensions)).

**Typical use.** Data-quality pipelines that flag suspicious records before they reach downstream reporting.

---

## 3. Evidence from applied studies, by domain

The table summarizes published evaluations. They are **single studies** on specific datasets, mostly preprints. Treat them as evidence of *where TFMs are worth piloting*, not as guarantees.

| Domain | Task | What the authors report | Source |
|---|---|---|---|
| **Healthcare** | Predicting 3-year conversion from mild cognitive impairment to Alzheimer's disease (N = 50 to 1,000 training samples) | TabPFN reached AUC 0.892 vs 0.860 for LightGBM, and "maintained strong AUC" at N = 50 where traditional models struggled | [Ye et al., 2026](https://arxiv.org/abs/2604.27195) |
| **Healthcare (caution)** | Clinical risk prediction, pre-registered simulation against the true risk | TFMs "are not a shortcut to calibrated clinical risk prediction" | [Ebrahim, 2026](https://arxiv.org/abs/2610.39065) |
| **Insurance** | Motor insurance pricing: claim frequency and severity | TabPFN "does not consistently outperform established baselines". It fell behind the GLM on claim frequency but was competitive on severity, where data are scarcer. Inference was substantially slower | [Deprez et al., 2026](https://arxiv.org/abs/2605.22892) |
| **Telecom** | Customer churn, judged by expected campaign profit and calibration, against **tuned** GBDTs | TabPFN-3.5 earned significantly more expected profit on two of five datasets (1.9% and 7.6%). One TFM's raw probabilities lost 15.7% of attainable profit until recalibrated | [Polas, 2026](https://arxiv.org/abs/2611.12942) |
| **Finance / accounting** | Predicting firms' next-year earnings changes | A TFM was more accurate than an LLM and the tree models compared. The authors note it is a single benchmark task and that some tree models are faster | [deHaan & Huang, 2026](https://arxiv.org/abs/2611.13550) |
| **Cybersecurity** | Memory-based malware detection with limited data | TabPFN surpassed Random Forest, LightGBM and XGBoost in low-data regimes by 2% to 6% across metrics, with higher computation time in one case | [Leroy et al., 2026](https://arxiv.org/abs/2601.07305) |
| **Materials R&D** | Surrogate model in Bayesian optimization | TFMs highly competitive with Gaussian processes, random forests and CatBoost, with no kernel selection | [Flöge et al., 2026](https://arxiv.org/abs/2611.12491) |
| **Science (astronomy)** | Estimating galaxy distances (photometric redshift) | TFMs matched or exceeded baselines trained on more than 40,000 galaxies using only 1,000 context examples | [Dey & Speagle, 2026](https://arxiv.org/abs/2610.39332) |
| **Energy** | Heat-load forecasting for district heating networks | A TFM-based forecaster (TabPFN-TS) outperformed all trained baselines over a full year, close behind a dedicated time-series foundation model | [Spoek et al., 2026](https://arxiv.org/abs/2608.20024) |

### What these studies have in common

1. **The advantage is largest when data is scarce.** Healthcare at N = 50, insurance severity, malware with limited samples, astronomy with 1,000 examples.
2. **Strong, domain-specific baselines remain hard to beat.** Insurance claim frequency is a good example: a GLM, the long-standing actuarial standard, still won.
3. **Ranking accuracy and decision value are different things.** The churn study shows a model can rank customers well and still lose money if its probabilities are miscalibrated.
4. **Inference cost is a recurring caveat.** It was mentioned in the insurance, cybersecurity and finance studies.

---

## 4. Use-case patterns by business function

**The basics.** A *use-case pattern* is a recurring combination of business decision, data shape and constraints. Recognizing the pattern tells you quickly whether a TFM is a plausible fit and which risks to plan for.

Each pattern below describes a common product setting, why a TFM fits, and what to watch for. These are general patterns, not descriptions of any specific organization.

### Risk and credit decisions
- **Setting:** approve or price applications for loans, insurance or trade credit.
- **Why a TFM fits:** new products and segments start with little outcome history, and probabilities feed directly into pricing.
- **Watch for:** regulatory explainability (consider a distilled tree student with TreeSHAP), calibration, fairness audits across segments, and stable model versions for audit trails.

### Customer analytics (churn, propensity, lifetime value)
- **Setting:** decide which customers receive a retention offer or a cross-sell campaign.
- **Why a TFM fits:** campaigns are frequent and each needs a fresh model, so fast, tuning-free models shorten the cycle.
- **Watch for:** evaluate on **campaign profit**, not only AUC, and recalibrate probabilities before using thresholds ([Polas, 2026](https://arxiv.org/abs/2611.12942)).

### Operations and predictive maintenance
- **Setting:** predict equipment failures from sensor summaries and maintenance logs.
- **Why a TFM fits:** failures are rare, so each machine type has few labelled failures, and there are many machine types (many small datasets).
- **Watch for:** time-based validation (no future data in the context) and drift as equipment ages.

### Demand and load forecasting
- **Setting:** forecast sales, energy load or staffing needs.
- **Why a TFM fits:** time-series extensions of TFMs adapt at inference time from recent observations rather than by repeated retraining ([Spoek et al., 2026](https://arxiv.org/abs/2608.20024); [Hoo et al., 2025](https://arxiv.org/abs/2501.02945)).
- **Watch for:** compare against dedicated forecasting models, and validate with rolling-origin backtests.

### Healthcare and life sciences
- **Setting:** clinical risk scores, trial-cohort analytics, omics data with thousands of features and few patients.
- **Why a TFM fits:** small cohorts, and wide-table checkpoints exist for high-dimensional biological data ([Kolberg et al., 2025](https://arxiv.org/abs/2510.06162)).
- **Watch for:** calibration ([Ebrahim, 2026](https://arxiv.org/abs/2610.39065)), external validation on a different site or cohort, and data-privacy requirements, because the context contains patient records.

### Security and fraud
- **Setting:** detect malware, intrusions or fraudulent transactions.
- **Why a TFM fits:** new attack types start with very few labelled examples ([Leroy et al., 2026](https://arxiv.org/abs/2601.07305)).
- **Watch for:** **adversarial pressure.** If attackers can influence which rows enter the context, they can poison predictions ([Nassiri et al., 2026](https://arxiv.org/abs/2611.29627)). Latency budgets in real-time fraud usually call for a distilled student.

### Multi-tenant software platforms
- **Setting:** a software product that offers predictions to each of its customers on that customer's own data, for example lead scoring inside a sales tool.
- **Why a TFM fits:** instead of training and maintaining one model per tenant, the platform keeps one pretrained model and swaps in each tenant's data as the context.
- **Watch for:** strict isolation of each tenant's context, per-tenant validation, and GPU cost per tenant.

---

## 5. Hands-on: measuring business value

The two scripts in this chapter turn the claims above into numbers you can reproduce and adapt.

```bash
python 09_industry_applications/code/01_decision_value.py        # AUC vs calibration vs campaign profit
python 09_industry_applications/code/02_many_small_datasets.py   # one model for many tenants
```

### 5.1 From AUC to money

**The basics.** A churn model creates value only through the customers it selects for an offer. The right evaluation is *expected campaign profit*, not AUC.

**How it works.** `01_decision_value.py` simulates 9,000 customers with a known true churn probability and illustrative economics: €200 saved per retained churner, €20 per offer, 30% offer acceptance. Targeting a customer pays off when their churn probability exceeds the **break-even threshold**, 20 / (0.30 × 200) ≈ 0.33. That threshold is only correct if the model's probabilities are calibrated. Each model trains on 2,000 rows and is scored on 5,000 test customers (M1 CPU):

| Model | ROC AUC | ECE | Profit at break-even threshold | Profit with threshold tuned on validation |
|---|---|---|---|---|
| TabICL | **0.842** | **0.009** | **€14,294** | €14,276 |
| HistGBDT | 0.794 | 0.122 | €9,816 | €10,477 |
| HistGBDT + isotonic calibration | 0.803 | 0.019 | €10,975 | €11,167 |
| *Oracle (true probabilities)* | — | — | *€15,122* | — |

**Example reading.** The uncalibrated GBDT loses about €660 at the business-derived threshold compared with a tuned one, purely because of miscalibration. Isotonic calibration recovers part of that. The TFM captured 95% of the oracle profit without any threshold tuning, because its probabilities were already well calibrated. That is the mechanism behind the published churn finding that probability reliability, not only ranking, drives profit ([Polas, 2026](https://arxiv.org/abs/2611.12942)).

**In practice.** Report profit, or another decision metric, alongside AUC in every model review. Recalibrate before using a business-derived threshold, whichever model you choose.

### 5.2 One model for many small datasets

**The basics.** Many products need a separate model per region, client or machine type, each with little data. Maintaining hundreds of models is expensive.

**How it works.** `02_many_small_datasets.py` simulates 20 tenants with 150–600 rows each, sharing some structure but differing in detail. It compares three strategies:

| Strategy | Mean AUC | Worst-tenant AUC | Models to maintain | Time |
|---|---|---|---|---|
| A. One GBDT per tenant | 0.781 | 0.661 | 20 | 8.0 s |
| B. One global GBDT with tenant ID | 0.792 | 0.689 | 1 | 1.7 s |
| C. One TFM, each tenant's rows as context | **0.823** | **0.719** | 1 | 14.1 s |

**Example reading.** The TFM gave the best average *and* the best worst case, while being a single artifact. The global GBDT is the cheapest to run, and a strong option when compute dominates. Per-tenant GBDTs were worst on every axis here: too little data per model.

**In practice.** Results depend on how similar tenants are and how much data each has. Run this comparison on your own tenants before choosing an architecture, and keep each tenant's context isolated ([§4, Multi-tenant platforms](#multi-tenant-software-platforms)).

---

## 6. Responsible use: fairness, governance and accountability

**The basics.** Decisions about credit, insurance, employment or health affect people's lives and are often regulated. A model that is accurate on average can still be unfair to a subgroup, and an organization must be able to explain and defend its decisions.

**How it works.** Three questions apply to any model, and TFMs add a twist to each:

| Question | General practice | TFM-specific consideration |
|---|---|---|
| **Is it fair across groups?** | Measure error rates and calibration per protected or relevant group | Causal pretraining does not guarantee fairness: an empirical study found TabPFN's fairness improvements "moderate and inconsistent, particularly under missing-not-at-random (MNAR) covariate shifts", and concluded further fairness interventions are needed ([Liu et al., 2026](https://arxiv.org/abs/2601.17912)) |
| **Can we explain individual decisions?** | Feature attributions, reason codes, documentation | Explanations depend on the context; version them with it, or explain a validated distilled student ([Ch. 06 §4](../06_evaluation_interpretability_and_tuning/README.md#4-interpretability)) |
| **Is it well calibrated for the people it affects?** | Calibration by subgroup | Do not assume pretraining yields calibrated risk; check it ([Ebrahim, 2026](https://arxiv.org/abs/2610.39065)) |

**Example.** A credit model scores applicants accurately overall, but its predicted default probabilities are systematically too high for applicants with short credit histories, a group that is often younger. Checking calibration per group, not only overall, reveals this before launch.

**In practice.** Include per-group metrics in the release evaluation suite ([Ch. 07 §7](../07_production_and_mlops_at_scale/README.md#7-testing-a-release)), document the context data and its provenance as part of the model, and involve the people responsible for compliance before the pilot, not after.

---

## 7. Estimating cost and value

**The basics.** A TFM pilot should answer one question: does the value of better predictions exceed the extra cost of serving them? Both sides can be estimated before writing production code.

**How it works.**

```
annual value ≈ decisions per year × value per correct decision × improvement in decision quality
annual cost  ≈ inference compute + engineering and operations time + licence fees
```

*Improvement in decision quality* should come from your offline evaluation of the **decision** (expected profit at the operating threshold), not from AUC alone ([Chapter 10, Problem 4](../10_production_problems_playbook/README.md#4-offline-gains-that-do-not-move-business-metrics)).

**Example (illustrative numbers only).** A retention team sends offers to 200,000 customers a year. Each correctly targeted offer is worth €40, and the TFM selects 1.5% more of the right customers than the tuned GBDT at the same budget: 200,000 × 0.015 × €40 = **€120,000 per year**. Scoring runs as one nightly GPU batch job. If that job, plus engineering time to maintain a second model type, costs less than €120,000 a year, and the licence permits commercial use, the pilot is worth continuing. If the improvement were 0.1%, the value would be €8,000 and the simpler GBDT would win.

**In practice.** Re-estimate value at the shadow-deployment stage with live data. Offline gains often shrink online.

### 7.1 Build, buy or host

| Option | What it means | Good fit | Watch for |
|---|---|---|---|
| **Open weights, self-hosted** | Run an openly licensed model on your own hardware | Sensitive data, predictable volume, in-house ML operations | GPU operations, upgrades, licence terms of the specific weights |
| **Commercial licence, self-hosted** | Licence a non-commercial checkpoint for commercial use | You need a specific model's accuracy and keep data in-house | Licence cost, version pinning, vendor dependency |
| **Hosted API** | Send rows to a provider's service | Prototyping, low volume, no GPUs | Data leaves your infrastructure; network latency; pricing at scale |
| **Distilled student** | Use any of the above offline, serve a GBDT or MLP | High volume, strict latency, regulated explanations | Fidelity gap; re-distillation after each context refresh |

---

## 8. A practical adoption roadmap

```mermaid
flowchart LR
    A[1. Pick a pilot<br/>small data, clear metric] --> B[2. Offline benchmark<br/>TFM vs tuned GBDT,<br/>production-like split]
    B --> C[3. Business evaluation<br/>profit / cost metric,<br/>calibration, latency]
    C --> D[4. Shadow deployment<br/>score live traffic,<br/>no decisions]
    D --> E[5. Controlled rollout<br/>canary, monitoring,<br/>fallback model]
    E --> F[6. Scale out<br/>distillation, cost control,<br/>license review]
```

| Stage | Exit criterion |
|---|---|
| 1. Pilot selection | A use case with fewer than about 50,000 labelled rows, a measurable business metric, and a tolerant latency budget |
| 2. Offline benchmark | The TFM beats a **tuned** GBDT by more than the fold-to-fold variation, under the correct split ([Ch. 04](../04_data_engineering_and_preprocessing/README.md), [Ch. 06](../06_evaluation_interpretability_and_tuning/README.md)) |
| 3. Business evaluation | Improvement holds on the business metric (profit, cost, risk), after calibration |
| 4. Shadow deployment | Live predictions match offline expectations; latency and memory within budget |
| 5. Controlled rollout | Monitoring and fallback in place ([Ch. 07](../07_production_and_mlops_at_scale/README.md)) |
| 6. Scale out | License cleared for commercial use; cost per prediction acceptable or distillation validated |

### When to stop a TFM pilot

Stopping is a legitimate outcome. Stop if:
- the tuned GBDT is equally accurate and far cheaper,
- the advantage disappears under the correct (grouped or temporal) split,
- the only viable model weights carry a license you cannot use, or
- latency requirements cannot be met even with a distilled student.

---

## Common Pitfalls

| Pitfall | Consequence | Remedy |
|---|---|---|
| Judging a pilot by AUC alone | A model that ranks well can still lose money at the operating threshold | Evaluate expected profit or cost of the decision (§5.1) |
| Using a business-derived threshold on uncalibrated probabilities | Too many or too few customers are targeted | Recalibrate first, or tune the threshold on validation data |
| Extrapolating one published study to your domain | Overconfident adoption decisions | Treat applied studies as reasons to pilot, then measure on your data |
| Comparing against an untuned or non-standard baseline | Inflated gains; the domain standard (e.g. a GLM) may still win | Compare with the model your organization actually uses today, tuned |
| Ignoring per-group performance | Unfair outcomes and regulatory exposure | Report per-group error and calibration in every release (§6) |
| Pooling tenants' data in one context | Data leakage between customers | Strictly isolate each tenant's context |
| Forgetting licence terms when moving from pilot to product | A non-commercial checkpoint ends up in production | Check the licence register at the scale-out stage ([Ch. 07 §6](../07_production_and_mlops_at_scale/README.md#6-license-register-snapshot-november-2026-verify-before-use)) |

---

## Interview Questions

<details><summary>[Mid] <b>Q1. Where would you expect a TFM to add the most value in a business, and why?</b></summary>

Where labelled data is scarce or new, for example new products, rare events, specialist domains or many small per-segment datasets, and where probabilities feed decisions. Published studies consistently show the largest gains in low-data regimes. The advantage tends to shrink on large data and against tuned, domain-standard baselines.
</details>

<details><summary>[Senior] <b>Q2. A stakeholder wants to replace the actuarial GLM with a TFM. How do you respond?</b></summary>

Run a fair comparison on the actuarial metrics that matter, with the correct split and calibration checks, and include the GLM's regulatory and explainability advantages in the assessment. The motor-insurance study found TabPFN behind the GLM on claim frequency but competitive on severity. A plausible outcome is a hybrid: keep the GLM where it wins, and pilot the TFM on data-scarce components.
</details>

<details><summary>[Senior] <b>Q3. Your multi-tenant platform wants per-customer predictions. Why might a TFM fit, and what are the risks?</b></summary>

One pretrained model can serve every tenant by swapping in that tenant's data as the context, which avoids training and maintaining thousands of models. The risks are tenant data isolation (the context is raw customer data), per-tenant validation, GPU cost, context poisoning by tenants, and license terms for commercial use.
</details>

<details><summary>[Mid] <b>Q4. How would you estimate whether a TFM pilot is worth productionizing?</b></summary>

Estimate annual value as decisions per year times value per correct decision times the improvement in decision quality, measured on the decision metric rather than AUC. Compare that with inference compute, engineering and operations time, and licence fees. Re-estimate with live data during shadow deployment, because offline gains often shrink online.
</details>

<details><summary>[Mid] <b>Q5. Why can a model with better AUC lose money in a churn campaign?</b></summary>

Campaign decisions use probability thresholds and expected value. A model that ranks well but is miscalibrated chooses the wrong number of customers or the wrong cut-off. The telecom churn study found one TFM lost 15.7% of attainable profit until it was recalibrated. In this chapter's simulation, the uncalibrated GBDT lost about €660 at the break-even threshold compared with a tuned threshold.
</details>

<details><summary>[Senior] <b>Q6. How do you derive a decision threshold from business numbers, and what does it assume?</b></summary>

Target a customer when the expected gain is positive: p × acceptance × value > offer cost, so the threshold is cost ÷ (acceptance × value). It assumes the predicted probability p is calibrated, and that value, cost and acceptance are known and roughly constant. If the model is miscalibrated, recalibrate it or tune the threshold on validation data, and revisit the numbers when the campaign economics change.
</details>

<details><summary>[Senior] <b>Q7. Does causal pretraining make a TFM fair?</b></summary>

No. An empirical study of TabPFN found its fairness improvements were moderate and inconsistent, particularly under missing-not-at-random shifts, and concluded that causal pretraining is helpful but insufficient. Measure error rates and calibration per group, apply fairness interventions where needed, and document the context data as part of the model.
</details>

---

## References for This Chapter

Full, verified entries are in [REFERENCES.md](../REFERENCES.md) (sections "Applied studies" and "Industry practice").

| Topic | Key sources |
|---|---|
| Healthcare | Ye et al. 2026, [arXiv:2604.27195](https://arxiv.org/abs/2604.27195); Ebrahim 2026, [arXiv:2610.39065](https://arxiv.org/abs/2610.39065) |
| Insurance | Deprez, Verbeke & Verdonck 2026, [arXiv:2605.22892](https://arxiv.org/abs/2605.22892) |
| Telecom churn and decision value | Polas 2026, [arXiv:2611.12942](https://arxiv.org/abs/2611.12942) |
| Finance | deHaan & Huang 2026, [arXiv:2611.13550](https://arxiv.org/abs/2611.13550) |
| Security | Leroy, Dass & Ullah 2026, [arXiv:2601.07305](https://arxiv.org/abs/2601.07305); Nassiri et al. 2026, [arXiv:2611.29627](https://arxiv.org/abs/2611.29627) |
| R&D and science | Flöge et al. 2026, [arXiv:2611.12491](https://arxiv.org/abs/2611.12491); Dey & Speagle 2026, [arXiv:2610.39332](https://arxiv.org/abs/2610.39332) |
| Energy and forecasting | Spoek et al. 2026, [arXiv:2608.20024](https://arxiv.org/abs/2608.20024); Hoo et al. 2025, [arXiv:2501.02945](https://arxiv.org/abs/2501.02945) |
| Fairness | Liu, Khalil & Goel 2026, [arXiv:2601.17912](https://arxiv.org/abs/2601.17912) |
| Product roles | TabPFN-2.5, [arXiv:2511.08667](https://arxiv.org/abs/2511.08667); TabArena, [arXiv:2506.16791](https://arxiv.org/abs/2506.16791); LimiX, [arXiv:2509.03505](https://arxiv.org/abs/2509.03505) |

**Next:** [Chapter 08: Interview Prep](../08_interview_prep/README.md) · [Decision Guide](../cheatsheets/decision_guide.md)
