# Chapter 04 · Data Engineering and Preprocessing for Tabular Foundation Models

> **Summary**
> 1. TFMs remove much manual preprocessing (scaling, imputation, some encoding). They do **not** remove the need for correct splits, leakage control and a clean schema.
> 2. The most damaging real-world failure is **leakage**: information that will not exist at prediction time reaching training or evaluation ([Kaufman et al., 2012](https://doi.org/10.1145/2382577.2382579)).
> 3. With a TFM, **the training set is read at every prediction**. Data quality, deduplication and row selection directly shape every output.

**Prerequisites:** [Chapter 02](../02_tabpfn_and_in_context_learning/README.md). **Reading time:** about 80 minutes.

---

## 1. What a TFM handles for you

**The basics.** Classic pipelines spend much effort making data "model-ready": scaling numbers, filling gaps, encoding categories. TFMs include their own preprocessing, designed together with the pretraining prior.

**How it works.** TabPFN v2 handles missing values and categorical features natively ([Hollmann et al., 2025](https://doi.org/10.1038/s41586-024-08328-6)). Both TabPFN and TabICL normalize features internally and build an *ensemble* of predictions, each using a slightly different randomized transformation of the input: for example a different feature order or normalization, and in TabICL also a shuffled class order (`feat_shuffle_method`, `class_shuffle_method`, `norm_methods`). Averaging over these views makes predictions robust to arbitrary choices such as column order.

| Step | GBDT | TFM (TabPFN / TabICL) | Your responsibility |
|---|---|---|---|
| Feature scaling | Not needed | Handled internally | — |
| Missing values | Native | Native (TabPFN v2 and later) | Understand *why* values are missing: missingness can leak the label |
| Categorical columns | Native in CatBoost; configurable in LightGBM and HistGBDT | Pass indices (TabPFN `categorical_features_indices`) or encode as integers | Use identical encodings in training and serving |
| High-cardinality categories (IDs, postcodes) | Target or ordered encoding | Older TFMs struggle; TabPFN-3.5 explicitly targets them | Drop, group rare levels, or target-encode **inside** cross-validation |
| Free text | Embeddings or bag-of-words | TabSTAR, TabPFN-3.5 (or Plus) | Alternatively embed text and append numeric columns |
| Dates and times | Engineer features | Engineer features | Never use timestamps from after the prediction time |
| Very wide tables | No practical limit | Checkpoint-dependent limits | Feature selection ([Ch. 05](../05_overcoming_scale_limits/README.md)) |

**Example.** A raw table with mixed units, 5% missing values and string categories can be passed to a TFM after converting strings to integer codes. The same table needs imputation and scaling before an MLP.

**In practice.** Give a TFM clean, minimally transformed features. Feature engineering that encodes **domain knowledge**, such as debt-to-income ratios, time since last purchase or aggregates per customer, can still improve accuracy, so measure it.

---

## 2. Leakage

**The basics.** Leakage is any route by which information unavailable at prediction time enters training or evaluation. It produces models that look excellent offline and fail in production ([Kaufman, Rosset, Perlich & Stitelman, ACM TKDD 2012](https://doi.org/10.1145/2382577.2382579)).

**How it works.** Leakage takes several forms:

| Type | Example | How to detect or prevent it |
|---|---|---|
| **Target leakage** | Using `refund_issued` to predict `customer_churned`; refunds often follow the churn decision | For every column ask: "Is this known at the moment of prediction?" |
| **Preprocessing leakage** | Target encoding or feature selection fitted on all rows before cross-validation | Put every fitted step inside a scikit-learn `Pipeline` |
| **Temporal leakage** | A random split on time-ordered data | Split by time ([§3](#3-choosing-a-split-that-matches-production)) |
| **Group leakage** | The same patient or customer in both training and test sets | `GroupKFold` |
| **Duplicate leakage** | Identical rows on both sides of a split | Deduplicate before splitting |
| **Context leakage** (TFM-specific) | Evaluation rows accidentally included in the context passed to `fit` | Assert disjoint indices; never fit on evaluation data |

**Example.** `code/01_leakage_demo.py` creates a target that is pure random noise, so no model can genuinely predict it. With a customer-ID column target-encoded on all rows *before* cross-validation, a GBDT reaches ROC AUC **0.873**. With the encoder inside the pipeline, the honest result is **0.504**, which is chance.

**In practice.** When results look better than expected, investigate leakage before reporting them. Production engineering guidance makes the same point about time: "If you produce a model based on the data until January 5th, test the model on the data from January 6th and after" ([*Rules of Machine Learning*, Rule #33](https://developers.google.com/machine-learning/guides/rules-of-ml)). [Chapter 10](../10_production_problems_playbook/README.md) covers point-in-time correct feature pipelines.

---

## 3. Choosing a split that matches production

**The basics.** A validation split is a **simulation of deployment**. If the model will predict next month's customers, validation must predict a period later than the data it learns from.

**How it works.**

```mermaid
flowchart TD
    Q1{Rows ordered in time, and<br/>you predict the future?} -->|Yes| T[Time-based split<br/>context strictly earlier than queries]
    Q1 -->|No| Q2{Several rows per entity?<br/>patient, user, store}
    Q2 -->|Yes| G[GroupKFold or StratifiedGroupKFold]
    Q2 -->|No| Q3{Classification?}
    Q3 -->|Yes| S[Repeated StratifiedKFold]
    Q3 -->|No| K[Repeated KFold]
```

**Example.** `code/02_split_strategies.py` simulates patients with eight rows each. The rows of one patient share a patient-specific signature, and the label depends on the patient.

| Model | Random split AUC | GroupKFold AUC | Optimism |
|---|---|---|---|
| HistGBDT | 0.764 | 0.617 | +0.147 |
| TabICL | 0.812 | 0.622 | **+0.189** |

Under the random split, the TFM appears much stronger. Under the correct split, the two models tie. A model that attends to near-identical context rows is very good at *recognizing* an entity it has already seen, and a random split rewards exactly that.

A second script, `code/04_time_split.py`, simulates 24 months of drifting customer behaviour (the effect of one feature fades while another grows):

| Model | Random 5-fold AUC | Time-based AUC (past → future) |
|---|---|---|
| TabICL | 0.776 | 0.744 |
| HistGBDT | 0.731 | 0.698 |

Both models look about 0.03 AUC better under the random split, because it lets them learn from the future. The model ranking happens to survive here, but the absolute numbers do not. Business cases built on them would overpromise.

**In practice.** BeyondArena found that trees and trained deep models "still dominate on grouped or large data" ([Purucker et al., 2026](https://arxiv.org/abs/2606.30410)). Evaluating grouped data with a random split overestimates every model, and TFMs in particular, which can lead to the wrong model choice.

---

## 4. One preprocessing pipeline for GBDTs and TFMs

**The basics.** A single, reusable pipeline makes comparisons fair and keeps training and serving consistent.

**How it works.**

```python
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

pre = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                            encoded_missing_value=-1), sel(dtype_include=["object", "category"]))],
    remainder="passthrough",             # numeric columns pass through unchanged
    verbose_feature_names_out=False,
)
model = Pipeline([("pre", pre), ("clf", tfm_or_gbdt)])
```

Ordinal encoding maps each category to an integer and keeps the number of columns unchanged. One-hot encoding creates one column per category and can push a table past a TFM's feature limit. `handle_unknown` maps unseen categories at serving time to a reserved code instead of failing.

**Example.** `code/03_pipeline_mixed_types.py` uses the OpenML *adult* dataset (14 columns, 8 categorical, with missing values). Reference run with 3,000 training and 2,000 test rows on an M1 CPU: HistGBDT AUC 0.9076 and log loss 0.3347 in 0.6 s; TabICL AUC 0.9116 and log loss 0.3101 in 13.4 s.

**In practice.** The TFM's edge here is small and costs about 20 times more compute. Whether that trade-off is worthwhile depends on the product's latency and cost constraints, not only on accuracy. Persist the fitted encoder together with the model, so serving uses exactly the same category mapping.

---

## 5. Curating the context

**The basics.** For a GBDT, a mislabelled training row nudges a few splits during training. For a TFM, **every training row is evidence the model consults at every prediction**.

**How it works.**

| Practice | Reason |
|---|---|
| Deduplicate rows | Duplicates act as over-weighted evidence |
| Audit label quality on a sample | Noisy labels in the context produce noisy predictions |
| Keep a frozen, versioned context snapshot | Same weights + same context + same code gives the same predictions ([Ch. 07](../07_production_and_mlops_at_scale/README.md)) |
| Control who can add rows to the context | Inserted rows can steer predictions. A 2026 preprint found backdoor context poisoning gave "strong targeted control" over TabPFN-2.5 and TabICL ([Nassiri et al., 2026](https://arxiv.org/abs/2611.29627)) |
| Handle class imbalance deliberately | Context class ratios shape predicted probabilities. Stratify subsamples, and recalibrate if you rebalance |

**Example.** A reference library is only as useful as its catalogue. A librarian who shelves damaged or misfiled books makes every later search worse. The context is the TFM's library.

**In practice.** Treat a context update as a model release, with validation, review and rollback ([Chapter 10, Problem 3](../10_production_problems_playbook/README.md)).

---

## 6. Missing values

**The basics.** A missing value is a cell with no recorded measurement. *Why* it is missing matters more than *how many* are missing.

**How it works.** [Rubin (*Biometrika*, 1976)](https://doi.org/10.1093/biomet/63.3.581) introduced the standard classification:

| Mechanism | Meaning | Example | Consequence |
|---|---|---|---|
| **MCAR**: missing completely at random | Missingness is unrelated to any value | A sensor drops readings at random | Ignorable for prediction; any reasonable handling works |
| **MAR**: missing at random | Missingness depends only on *observed* columns | Older customers skip an optional field more often | Models can learn around it from the observed columns |
| **MNAR**: missing not at random | Missingness depends on the missing value itself | High earners decline to report income | The *fact* of missingness carries information |

TFMs and modern GBDTs accept missing values directly, so the main decision is not *how to impute* but *whether missingness is legitimate signal*.

**Example.** In credit data, "employer not provided" can be strongly predictive of default. That is genuine signal if the field is also empty at application time. It is leakage if the field is only filled in later by a collections team.

**In practice.**
- Keep missing values as missing (or add an explicit indicator) rather than silently filling them with a constant that looks like a real value.
- Check that the missingness pattern in training matches serving. A field that is never empty in historical data but often empty in live traffic is a classic training–serving skew ([Chapter 10, Problem 1](../10_production_problems_playbook/README.md#1-trainingserving-skew)).

---

## 7. Class imbalance

**The basics.** A dataset is imbalanced when one class is rare: fraud, equipment failure, disease. The rare class is usually the one that matters.

**How it works.** There are three different goals, and they need different tools:

| Goal | Approach |
|---|---|
| **Good ranking** (who is riskiest?) | Usually no rebalancing needed; evaluate with PR AUC and ROC AUC |
| **Calibrated probabilities** (what is the risk?) | Keep the natural class ratio in the context, and check calibration ([Ch. 06](../06_evaluation_interpretability_and_tuning/README.md#2-calibration)) |
| **Good decisions** (act or not?) | Choose the decision threshold from the costs of false positives and false negatives, on validation data |

For a TFM, the class ratio in the context works like a prior: if 50% of context rows are fraud, the model will predict fraud far more often than the true 1% base rate justifies. If you rebalance or subsample, correct the probabilities back to the true base rate. [Saerens, Latinne & Decaestecker (*Neural Computation*, 2002)](https://doi.org/10.1162/089976602753284446) give the standard correction for a change in class priors. Alternatively, recalibrate on held-out data. Oversampling methods such as SMOTE ([Chawla et al., *JAIR* 2002](https://doi.org/10.1613/jair.953)) create synthetic minority rows. With a TFM they become context evidence that never existed, so validate carefully if you use them.

**Example.** A fraud model with a 1% base rate and a stratified 2,000-row context contains about 20 fraud rows. A subsample-ensemble with a guaranteed minimum per class ([Chapter 05](../05_overcoming_scale_limits/README.md)) keeps those rare rows present in every member's context.

**In practice.** Decide which of the three goals you need before changing the data. Many teams rebalance by habit and then wonder why their probabilities are wrong.

---

## 8. Feature engineering that still pays off

**The basics.** TFMs make *mechanical* preprocessing unnecessary. *Domain* feature engineering, which adds information the raw columns do not express directly, still helps.

**How it works.** A model sees one row at a time. Information that lives *across* rows or *across* tables, or that requires domain arithmetic, is invisible unless you compute it.

| Feature type | Example | Why the model cannot derive it alone |
|---|---|---|
| Ratios | debt ÷ income; price ÷ area | Requires knowing which columns to combine |
| Time since an event | days since last purchase; account age | Raw timestamps are not comparable across rows |
| Aggregates over history | number of orders in the last 30 days | Needs other rows or tables |
| Calendar features | day of week, holiday flag, month | Seasonality hidden in a timestamp |
| Text or ID embeddings | embedding of a product description | Free text is not numeric |

Every aggregate must be computed **as of the prediction time** (a point-in-time join, [Chapter 10, Problem 2](../10_production_problems_playbook/README.md#2-future-information-in-training-features-point-in-time-leakage)). Otherwise it leaks the future.

**In practice.** Add features one group at a time and keep only those that improve the cross-validated proper score. Each added column also consumes the TFM's feature budget.

---

## 9. A pre-flight checklist before fitting any model

| Check | Question to answer |
|---|---|
| Prediction time | For every column: is this value known at the moment of prediction? |
| Split | Does the validation split mimic deployment (time, groups)? |
| Duplicates | Are there exact or near-duplicate rows across the split? |
| Missingness | Is the missingness pattern the same in training data and live traffic? |
| Categories | Are unseen categories handled at serving time? |
| Class ratio | Is the context's class ratio the real base rate, or has it been changed? |
| Units and schema | Are units, encodings and column order identical in training and serving? |
| Size limits | Are rows, features and classes within the checkpoint's pretraining range? |

---

## Common Pitfalls

| Pitfall | Remedy |
|---|---|
| One-hot encoding a column with thousands of levels for a TFM | Ordinal or target encoding inside the pipeline, grouping rare levels, or dropping the column |
| Different category-to-code mappings in training and serving | Persist the fitted encoder with the model artifact |
| Random split on time-ordered data | Time-based split, with the context strictly earlier than the queries |
| Passing raw string columns to a TFM API | Encode first, or check that the API's type inference does what you expect |
| Results that look too good to be true | Investigate leakage before celebrating |

---

## Interview Questions

<details><summary><b>Q1. Why is leakage especially damaging with TFMs?</b></summary>

It is not more likely, but it acts more directly. A TFM conditions every prediction on the full context, so leaked features or rows influence every output. There is also a new form, context leakage: evaluation rows placed in the context let the model effectively look up the answer.
</details>

<details><summary><b>Q2. How do you split data in which each customer has many rows?</b></summary>

Use GroupKFold or StratifiedGroupKFold on the customer identifier, so no customer appears on both sides of a split. If time also matters, split by time first and then ensure group separation.
</details>

<details><summary><b>Q3. Do TFMs need feature scaling?</b></summary>

Generally not. TabPFN and TabICL normalize internally and ensemble over several randomized transformations. Domain-informed engineered features can still help, so measure them.
</details>

<details><summary><b>Q4. Income is missing for 20% of applicants. What do you do?</b></summary>

First establish the mechanism. If high earners decline to answer (MNAR), missingness is informative: keep the value as missing or add an indicator, and let the model use it, as long as the field is equally often missing at prediction time. Avoid filling with a constant that looks like a real income. Check that the missing rate in live traffic matches the training data.
</details>

<details><summary><b>Q5. You subsampled a fraud dataset to 50% fraud for the context. What happens to the predicted probabilities, and how do you fix it?</b></summary>

The model treats the context ratio as the prior, so predicted fraud probabilities are far too high. Either keep the true ratio and tune the decision threshold, or correct the probabilities back to the true base rate (Saerens et al., 2002), or recalibrate on held-out data with the natural ratio.
</details>

<details><summary><b>Q6. Name three engineered features that still help a TFM, and why.</b></summary>

A ratio (debt-to-income) that requires domain knowledge to combine columns; a time-since-event feature, because raw timestamps are not comparable across rows; and an aggregate over history (orders in the last 30 days), because it needs other rows or tables. Aggregates must be computed as of the prediction time.
</details>

---

**Next:** [Chapter 05: Overcoming Scale Limits](../05_overcoming_scale_limits/README.md)
