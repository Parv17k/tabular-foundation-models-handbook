# Decision Guide: Which Tabular Model Should I Use? (Nov 2026)

One page. Heuristics, not laws. **Your validation split is the final judge.**

<p align="center"><img src="../assets/decision_flow.svg" alt="Decision flow for choosing a tabular model" width="900"></p>

## Step 1 · Hard constraints first

| Constraint | Implication |
|---|---|
| Commercial product, no vendor license | Avoid TabPFN 2.5+ weights (non-commercial). Consider TabPFN **v2** (attribution license), **TabICL/TabICLv2** (BSD-3), **Mitra-v2** (Apache-2.0), Kumo Tabular (OpenMDW-1.1: read it) |
| CPU only at serve time, ms-level latency | GBDT, or a TFM **distilled** into a GBDT/MLP |
| Data cannot leave your network | Local packages only, no hosted APIs |
| Regulated explanations | GBDT (TreeSHAP) or distilled student; document the context |

## Step 2 · Size and structure

| Training rows | i.i.d. data | Grouped / temporal data |
|---|---|---|
| < 1K | **TFM** (big advantage; little data to tune a GBDT on) | TFM vs GBDT with the right split |
| 1K – 10K | **TFM** first; GBDT as a sanity baseline | Compare both under GroupKFold / time split |
| 10K – 100K | Recent TFM (TabPFN-3.5, TabICLv2, Mitra-v2, …) vs tuned GBDT | GBDT often strong ([BeyondArena](https://arxiv.org/abs/2606.30410)) |
| 100K – 1M | Scale-ready TFM on GPU **vs** tuned GBDT, side by side | GBDT / trained deep models first |
| > 1M | GBDT (LightGBM/XGBoost/CatBoost) or trained deep nets; TFM via subsampling or distillation if it helps | GBDT |

## Step 3 · Special cases

| Situation | Try |
|---|---|
| > 10 classes | TabICL (`support_many_classes`), Mitra-v2, or a many-class wrapper |
| > 500–2,000 features | Checkpoint with higher limits (TabPFN-3.5, TabPFN-Wide), or feature selection inside CV |
| Text columns | TabSTAR, TabPFN-3.5(-Plus), or text embeddings + TFM/GBDT |
| Need prediction intervals | TFM native quantiles + conformal calibration |
| Max accuracy, hours of compute | AutoML ensembles that include TFMs |
| Forecasting | TabPFN-TS ([Hoo et al.](https://arxiv.org/abs/2501.02945)), TabICL forecaster, or dedicated TS models |

## Step 4 · The 30-minute protocol

1. Choose the split that mimics production ([Ch. 04](../04_data_engineering_and_preprocessing/README.md)).
2. Run a GBDT with early stopping and a TFM with defaults. Use 5-fold CV and log loss + AUC.
3. If the TFM wins by more than the fold-to-fold std: check latency, cost and license ([Ch. 07](../07_production_and_mlops_at_scale/README.md)).
4. If the difference is within the fold-to-fold variation: ensemble them, or keep the cheaper model.
5. Write down the versions (package, weights, context hash) of whatever you pick.

## Step 5 · Before production

1. Pin the package and model versions, and record weight checksums ([Ch. 10, Problem 12](../10_production_problems_playbook/README.md#12-silent-model-changes-from-upgrades-tfm-specific)).
2. Measure latency and memory at production context size, after warm-up ([Ch. 10, Problem 13](../10_production_problems_playbook/README.md#13-gpu-cost-memory-and-cold-start-surprises-tfm-specific)).
3. Run the release tests and plan a shadow → canary → A/B rollout ([Ch. 07 §7–8](../07_production_and_mlops_at_scale/README.md#7-testing-a-release)).
