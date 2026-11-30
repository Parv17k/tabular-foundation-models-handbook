# Chapter 03 · The Modern Tabular Landscape (snapshot: November 2026)

> **Summary**
> 1. Tabular modelling now has **four families**: GBDTs, deep tabular networks trained per dataset, in-context tabular foundation models (TFMs), and AutoML ensembles that combine them.
> 2. On standard i.i.d. benchmarks up to about 100,000 rows, **TFMs lead**. On grouped, temporal or very large data, **trees and trained deep models still often win** ([BeyondArena, NeurIPS 2026 D&B](https://arxiv.org/abs/2606.30410)).
> 3. Leaderboards change monthly, and many "state of the art" claims are **self-reported** in technical reports. §5 gives a checklist for reading them critically.

**Prerequisites:** Chapters [01](../01_tabular_foundations/README.md) and [02](../02_tabpfn_and_in_context_learning/README.md). **Reading time:** about 80 minutes.

<p align="center"><img src="../assets/timeline.svg" alt="Timeline of tabular foundation models 2022 to 2026" width="900"></p>

---

## 1. The four model families

**The basics.** Every tabular model in common use today belongs to one of four families. They differ in *where learning happens*: per dataset, through optimization (GBDTs and deep tabular models); once, in pretraining (TFMs); or by combining several models (AutoML).

**How they compare.**

| Family | Where learning happens | Strengths | Weaknesses |
|---|---|---|---|
| **GBDTs** (XGBoost, LightGBM, CatBoost) | Per dataset, by boosting | Fast CPU training and inference, scale to many millions of rows, mature tooling, low cost | Best results need tuning; no knowledge transfer between datasets |
| **Deep tabular** (RealMLP, TabM, FT-Transformer, TabR, ModernNCA) | Per dataset, by gradient descent | Strong when tuned and ensembled on larger data ([TabArena](https://arxiv.org/abs/2506.16791)); combine naturally with text and images | Slow to tune; sensitive to preprocessing |
| **TFMs** (TabPFN, TabICL, Mitra, LimiX, TabDPT, Kumo Tabular) | Once, in pretraining; adaptation happens in context | Strong with **no tuning**; very fast "training"; well-calibrated probabilities on small and medium data | Inference is heavy (GPU recommended); context-size limits; license restrictions on some weights; less proven on non-i.i.d. data |
| **AutoML ensembles** | Search and stacking across families | Highest accuracy when hours of compute are available | Expensive; complex artifacts; harder to explain |

**Example.** Consider three ways to staff a project. Hire a specialist and train them on this project alone (GBDT or deep model). Bring in a seasoned consultant who adapts on the spot (TFM). Or assemble a committee of both (AutoML). Each is right in different circumstances.

**In practice.** The families are complements, not rivals. A common production setup uses a TFM for fast, strong baselines, a GBDT for low-latency serving, and an ensemble when maximum accuracy justifies the cost.

---

## 2. Tabular foundation models: who's who

**The basics.** All current TFMs share the recipe from [Chapter 02](../02_tabpfn_and_in_context_learning/README.md): pretrain a transformer on many datasets, then predict new datasets in context. They differ in three design choices: **pretraining data** (synthetic, real, or both), **architecture** (how rows and cells are represented and how attention is organized), and **scope** (row and feature limits, task types).

**The models.** Each row comes from the model's paper or official repository. Dates are first arXiv versions.

| Model | First release | Pretraining data | Distinguishing idea, as stated by the authors | Weights license* |
|---|---|---|---|---|
| **TabPFN v2** | Jan 2025, *Nature* | Synthetic (SCM prior) | Per-cell two-way attention; ≤10K rows, ≤500 features | Custom license (Apache-2.0 plus attribution requirement) |
| **TabPFN-2.5 / 3 / 3.5** | Nov 2025 / May 2026 / Sep 2026 | Synthetic | 3.5: up to 1M rows and 20K features (README). API-only "Plus" and "Thinking" variants add test-time compute | **Non-commercial**; commercial license available |
| **Real-TabPFN** | Jul 2025 | Synthetic, then continued pretraining on curated real data | Real data improved downstream accuracy | not confirmed |
| **TabICL** | Feb 2025, ICML 2025 | Synthetic | Column-then-row attention builds fixed-size row embeddings, then ICL over rows; 500K rows | **BSD-3-Clause** |
| **TabICLv2** | Feb 2026, ICML 2026 | Synthetic (new generator, released) | Regression and classification; million-scale datasets under 50 GB GPU memory; open pretraining code | **BSD-3-Clause** |
| **Mitra** | Oct 2025, NeurIPS 2025 | Curated mixture of synthetic priors | Systematic study of which prior properties generalize | see model card |
| **Mitra-v2** | Sep 2026 | Synthetic only | 77M parameters; reports parity with a 1.6B-parameter model on TabArena | **Apache-2.0** |
| **LimiX-16M / 2M** | Sep 2025 | Synthetic | Models the joint distribution, including missingness; supports imputation and generation | Apache-2.0 (stated in paper) |
| **LimiX-2** | Sep 2026 | Synthetic (SCMs) | Learns p(x, y \| context) ("Contextual Mechanism Networks"); reports causal-structure recovery | check model card |
| **TabDPT** | Oct 2024; NeurIPS 2025 | **Real** data, with retrieval and self-supervision | Reports power-law scaling with model and data size | see repository |
| **Kumo Tabular S / M / L** | Nov 2026 | Synthetic | 27M / 61M / 214M parameters; row encoder plus ICL transformer; up to 150M cells | Weights **OpenMDW-1.1**; code Apache-2.0 |
| **TabSTAR** | May 2025, NeurIPS 2025 | Real tables with **text** fields | Unfreezes a text encoder; target-aware tokens | see repository |
| **CARTE** | Feb 2024, ICML 2024 | Real tables, as graphs | Embeds strings and column names; transfer without schema matching | see repository |

\* *Licenses checked in November 2026 against papers, READMEs and repository metadata. "Not confirmed" or "see repository" means no primary source confirmed a license. Always read the model card before commercial use.*

Sources: [TabPFN v2](https://doi.org/10.1038/s41586-024-08328-6) · [TabPFN-2.5](https://arxiv.org/abs/2511.08667) · [TabPFN-3](https://arxiv.org/abs/2605.13986) · [TabPFN-3.5](https://arxiv.org/abs/2609.17895) · [Real-TabPFN](https://arxiv.org/abs/2507.03971) · [TabICL](https://arxiv.org/abs/2502.05564) · [TabICLv2](https://arxiv.org/abs/2602.11139) · [Mitra](https://arxiv.org/abs/2510.21204) · [Mitra-v2](https://arxiv.org/abs/2609.04540) · [LimiX](https://arxiv.org/abs/2509.03505) · [LimiX-2](https://arxiv.org/abs/2609.17488) · [TabDPT](https://arxiv.org/abs/2410.18164) · [Kumo Tabular](https://arxiv.org/abs/2611.23001) · [TabSTAR](https://arxiv.org/abs/2505.18125) · [CARTE](https://arxiv.org/abs/2402.16785)

### 2.1 How the architectures differ

**The basics.** All TFMs must turn a table of any shape into something a transformer can process, then let query rows read from context rows. They differ in *what a token represents*.

**How it works.** Each description below is taken from the model's own paper abstract or technical report.

| Model | What a token represents | How queries use the context | Size (as stated) |
|---|---|---|---|
| TabPFN v2 | One token per **cell** | Alternating attention across a row's features and down each feature's column; test rows attend to training rows | not stated in sources used here |
| TabICL / TabICLv2 | Columns are embedded, then each **row** is compressed to a fixed-size vector | A transformer performs in-context learning over row vectors | not stated in sources used here |
| Mitra-v2 | A "small 2D Transformer backbone" operating over rows and columns | In-context prediction from labelled rows | 77M parameters |
| Kumo Tabular | "A table encoder compresses each row into an embedding" | "An in-context learning transformer predicts the unlabeled rows from the labeled ones" | 27M / 61M / 214M |
| LimiX, LimiX-2 | Variables and missingness modelled *jointly* | Query-based conditional prediction from a context-dependent joint model | Released as LimiX-16M and LimiX-2M |
| TabDPT | Rows; the authors "combine ICL-based retrieval with self supervised learning" | In-context learning over retrieved context rows | not stated in sources used here |
| CARTE | Table entries as a **graph**, with embedded strings and column names | Graph-attentional network; pretrained and then adapted | not stated in sources used here |
| TabSTAR | Features with text, encoded by an unfrozen text encoder, plus target tokens | Target-aware representations, then prediction | not stated in sources used here |

**Example.** The two dominant designs trade expressiveness for cost. Per-cell models (TabPFN v2) let every cell attend to every other cell in its row and column, which is expressive but grows with rows × features. Row-compression models (TabICL, Kumo Tabular) summarize each row first, so the expensive in-context step grows with rows only ([Chapter 05](../05_overcoming_scale_limits/README.md#1-where-the-cost-comes-from)).

**In practice.** For wide tables, prefer models whose cost does not multiply with the number of features, or check the checkpoint's stated feature range.

### 2.2 Task support

| Model | Classification | Regression | Other tasks stated by the authors |
|---|---|---|---|
| TabPFN v2 and later | Yes | Yes | Density estimation, data generation, embeddings (v2); time series via TabPFN-TS; relational and text data (3, 3.5) |
| TabICL (v1, v1.1) | Yes | No | — |
| TabICLv2 | Yes | Yes (quantile regression) | Forecasting (`TabICLForecaster`) |
| Mitra, Mitra-v2 | Yes | Yes | — |
| LimiX | Yes | Yes | Missing-value imputation, data generation |
| TabDPT | Yes | Yes | — |
| Kumo Tabular | Yes | Yes | Probabilistic regression benchmarks |

Sources: the papers and READMEs listed in §2.

### 2.3 Synthetic versus real pretraining data

**The basics.** Synthetic data is generated by a prior program. Real data comes from public table collections.

**How it works.** Synthetic data is unlimited, free of privacy issues, and cannot leak benchmark datasets. But it only covers the structures the prior can produce. Real data contains patterns no prior designer anticipated, but it is limited in quantity and must be carefully separated from evaluation datasets. Real-TabPFN showed that a *targeted* continued-pretraining phase on a small curated set of real datasets "yields superior downstream predictive accuracy compared to using broader, potentially noisier corpora" ([Garg et al., 2025](https://arxiv.org/abs/2507.03971)). TabDPT reports that real data "can contain useful signal not easily captured in synthetic training" ([Ma et al., 2024](https://arxiv.org/abs/2410.18164)).

**In practice.** For models trained on real data, check that benchmark datasets were excluded from pretraining. This is the "contamination" question in §5.

### 2.4 Large language models on tables

**The basics.** Rows can be written out as text ("age is 42, income is 50,000, …") and given to a large language model.

**How it works.** [TabLLM (Hegselmann et al., AISTATS 2023)](https://arxiv.org/abs/2210.10723) showed this helps in the **very-few-shot** regime, where world knowledge attached to column names matters. For ordinary numeric prediction with hundreds of rows or more, tabular-specific TFMs are the standard. TabDPT's authors note that attempts to repurpose LLMs for tabular in-context learning "have had limited success".

**In practice.** LLMs increasingly appear *around* TFMs rather than in place of them: generating features from free text, orchestrating pipelines, or explaining outputs.

---

## 3. What changed between generations

**The basics.** Progress since TabPFN v2 came from a small number of levers, each addressing a specific limitation.

| Lever | Limitation addressed | Examples |
|---|---|---|
| **Richer priors and data engines** | Real datasets that look unlike the prior | Mitra (prior mixtures), TabICLv2 (new generator), LimiX-2 (varied SCMs) |
| **Real-data pretraining** | Patterns missing from synthetic data | Real-TabPFN, TabDPT |
| **Scalable architectures** | Attention cost grows with rows × features | TabICL row embeddings; TabICLv2 scalable softmax; TabPFN-3 reduced KV cache and row chunking |
| **Better optimization** | Pretraining cost | TabICLv2 replaces AdamW with the Muon optimizer |
| **Test-time compute** | Accuracy ceiling of one forward pass | TabPFN-3 and 3.5 "Thinking" modes (API) |
| **Broader scope** | i.i.d., numeric-only tables | TabPFN-3.5: temporal and grouped data, text, images; TabPFN-TS for forecasting ([Hoo et al., 2025](https://arxiv.org/abs/2501.02945)) |
| **Distillation** | Inference latency | TabPFN-2.5 distillation into MLPs or tree ensembles ([Ch. 07](../07_production_and_mlops_at_scale/README.md)) |

**Example.** Scaling from 10,000 to 1,000,000 rows is a 100× increase in context. With attention costs that grow quadratically in context length, this required architectural and systems changes, not only bigger GPUs ([Chapter 05](../05_overcoming_scale_limits/README.md)).

---

## 4. Benchmarks

**The basics.** A benchmark is a fixed collection of datasets with an evaluation protocol, used to compare methods fairly. In tabular ML, the protocol matters as much as the datasets: tuning budget, splits, metrics and aggregation all change rankings.

| Benchmark | What it is | Why it matters |
|---|---|---|
| **Grinsztajn et al. 2022** | 45 curated "typical" tabular datasets | The classic reference for comparing trees and neural networks |
| **TabZilla** ([McElfresh et al. 2023](https://arxiv.org/abs/2305.02997)) | 19 algorithms × 176 datasets, with dataset-property analysis | Which data properties favour which model family |
| **TALENT** ([Ye et al. 2024](https://arxiv.org/abs/2407.00956)) | 300+ datasets and a large toolbox of methods | Breadth; used by many TFM papers |
| **TabArena** ([Erickson et al., NeurIPS 2025 D&B](https://arxiv.org/abs/2506.16791)) | A **living** benchmark: curated datasets, maintained model implementations, a public [leaderboard](https://tabarena.ai) with Elo ratings | The reference benchmark in 2026 TFM papers |
| **BeyondArena** ([Purucker et al., NeurIPS 2026 D&B](https://arxiv.org/abs/2606.30410)) | 142 curated datasets, including **temporal, grouped, text, high-cardinality and large** data | Tests the settings where TFMs are weakest |

**How TabArena ranks models.** An *Elo rating*, originally from chess, turns many pairwise comparisons ("model A beat model B on dataset D") into a single score per model. TabArena also separates *default*, *tuned* and *tuned + ensembled* configurations, because tuning budget changes rankings substantially.

**Worked example: reading an Elo gap.** Under the standard Elo model, the expected probability that model A beats model B is

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

| Elo gap (A − B) | Expected share of wins for A |
|---|---|
| 0 | 50% |
| 50 | 57% |
| 100 | 64% |
| 200 | 76% |
| 400 | 91% |

So when a technical report says a model leads by "over 200 Elo", it means that model is expected to beat the other on roughly three out of four datasets. It does *not* say by how much it wins on any dataset. A model can win often by tiny margins. Always look at the per-dataset scores as well.

**Two findings to know.**
1. **TabArena (2025):** "While gradient-boosted trees are still strong contenders on practical tabular datasets, … deep learning methods have caught up under larger time budgets with ensembling. At the same time, foundation models excel on smaller datasets." It also found that ensembles across model families advance the state of the art, and it warned about validation-set overfitting.
2. **BeyondArena (2026):** "current open-source tabular foundation models are competitive or excel on datasets up to 100k rows, while traditional tree-based and deep learning models still dominate on grouped or large data."

### 4.1 Where things stand in November 2026, as reported by the authors

- **TabPFN-3.5** (Sep 2026) reports a new state of the art on TabArena.
- **Mitra-v2** (Sep 2026) reports performance "at the level of the industry-scale TabFM and EXAONE Tabular models, while surpassing TabPFN-3 by a wide margin".
- **LimiX-2** (Sep 2026) reports outperforming "current dataset-specific models and tabular foundation models" on TabArena, TALENT and BCCO.
- **Kumo Tabular-L** (Nov 2026) reports ranking first on eight benchmarks, including TabArena and BeyondArena. It names LimiX-2 as runner-up on TabArena and TabPFN-3.5 on BeyondArena, and reports predicting 36× and 1.7× faster than them, respectively.

These claims **conflict** because each report was written at a different date, against different baseline versions, sometimes under different protocols. Use the live **[TabArena leaderboard](https://tabarena.ai)** as the reference point. Even then, the useful question is "which model wins on data like mine?", not "which model is first?"

---

## 5. Reading leaderboards critically

**The basics.** A leaderboard position is a measurement taken under specific conditions. Change the conditions and the ranking can change.

| Question to ask | Why it matters |
|---|---|
| Which **version** of each baseline was used? | "Beats TabPFN" means little without the version: v2 and 3.5 differ greatly |
| **Default, tuned, or tuned + ensembled?** | Comparing a tuned model with a default one is unfair in either direction |
| What **time and compute budget**? | A four-hour AutoML run and a three-second forward pass are different products |
| Who **ran** the evaluation? | Self-reported results and results from a neutral, maintained benchmark carry different weight |
| Which **data regimes**? | Small i.i.d. data and large, grouped or temporal data favour different models |
| Any **contamination**? | Models pretrained on real data must exclude benchmark datasets |
| How many datasets, and what **uncertainty**? | Rank and Elo differences need confidence intervals. Selecting configurations on too few datasets "leads to systematically over-optimistic performance estimates" ([Hog et al., 2026](https://arxiv.org/abs/2611.24214)) |
| **Latency and cost** reported? | A model 36× slower at similar accuracy may be the wrong choice |
| **License**? | Non-commercial weights cannot ship in a product without a separate license |

**Example.** A paper reports +80 Elo over a competitor. If the competitor was run with default settings and an older checkpoint while the new model was tuned, the gap may disappear in a like-for-like comparison.

---

## 6. Choosing a model family

| Situation | Start with | Also try |
|---|---|---|
| Up to about 10K rows; need the best accuracy quickly | A current TFM (TabPFN-3.5, TabICLv2, Mitra-v2) | GBDT baseline as a sanity check |
| Commercial product, permissive license required | TabICLv2 (BSD-3), Mitra-v2 (Apache-2.0), TabPFN v2 (attribution license); Kumo Tabular (OpenMDW-1.1, read the terms) | Commercial license for TabPFN 2.5+ |
| 100K to 1M rows | Tuned GBDT **and** a scalable TFM, side by side | Distil the TFM into a GBDT or MLP |
| More than 1M rows, or latency under 1 ms | GBDT | A TFM-distilled student ([Ch. 07](../07_production_and_mlops_at_scale/README.md)) |
| Text-heavy columns | TabSTAR, TabPFN-3.5 (or Plus), or text embeddings plus a TFM | Text features in a GBDT |
| Temporal or grouped data | GBDT with correct splits; TFMs that target non-i.i.d. data | Always validate with the correct split ([Ch. 04](../04_data_engineering_and_preprocessing/README.md)) |
| Hours of compute; maximum accuracy | AutoML ensembles that include TFMs | — |

A one-page version is in the [decision guide](../cheatsheets/decision_guide.md).

### 6.1 Running your own comparison

**The basics.** Public leaderboards average over many datasets. Your decision depends on *your* data.

**How it works.**
1. Shortlist two or three TFMs that fit your license and hardware constraints, plus a tuned GBDT.
2. Use the split that matches production ([Chapter 04](../04_data_engineering_and_preprocessing/README.md#3-choosing-a-split-that-matches-production)).
3. Score with a proper scoring rule and a decision metric, with repeated cross-validation ([Chapter 06](../06_evaluation_interpretability_and_tuning/README.md#1-a-fair-comparison-protocol)).
4. Record latency and memory at your production batch size.

**Example.** [`06_evaluation_interpretability_and_tuning/code/01_mini_arena.py`](../06_evaluation_interpretability_and_tuning/code/01_mini_arena.py) is a small harness you can point at your own datasets. For larger studies, the [TabArena code](https://github.com/autogluon/tabarena) runs the benchmark protocol on new models and datasets.

---

## 7. Hands-on: watching a model family improve

**The basics.** Leaderboards report progress across generations. Because TabICL releases every checkpoint openly, you can measure that progress on your own machine.

**How it works.** `code/01_model_generations.py` runs three TabICL checkpoints, v1 (February 2025), v1.1 (May 2025) and v2 (February 2026), against an early-stopped HistGradientBoosting baseline. It uses 5-fold stratified cross-validation and log loss on three datasets: breast cancer, a harder synthetic task, and the OpenML *credit-g* credit-risk table.

```bash
python 03_the_modern_tabular_landscape/code/01_model_generations.py
```

**Example.** Reference run (M1 CPU, `n_estimators=4`; log loss, lower is better):

| Dataset | HistGBDT | TabICL v1 | TabICL v1.1 | TabICL v2 |
|---|---|---|---|---|
| breast_cancer | 0.0987 | 0.0663 | 0.0640 | **0.0611** |
| credit-g | 0.5210 | 0.4854 | 0.4873 | **0.4763** |
| synthetic_hard | 0.4660 | 0.3450 | 0.3085 | **0.2336** |
| **Average rank** | 4.00 | 2.67 | 2.33 | **1.00** |

Each generation improved on average, and the largest gain came on the hardest problem: v2 cut log loss by about a third relative to v1. On *credit-g*, v1.1 was marginally worse than v1, a reminder that version upgrades do not improve every dataset. That is why [Chapter 10, Problem 12](../10_production_problems_playbook/README.md#12-silent-model-changes-from-upgrades-tfm-specific) recommends pinning versions and testing upgrades.

**In practice.** Swap in your own datasets, add other models you are considering, and keep the split that matches production. Three datasets illustrate a trend; they do not establish one.

---

## Common Pitfalls

| Pitfall | Consequence | Remedy |
|---|---|---|
| Choosing a model from the top of a leaderboard alone | The winner on average may lose on your data regime | Run your own comparison (§6.1, §7) |
| Comparing models without naming versions | "Model X beats TabPFN" is meaningless across v2 and 3.5 | Always state checkpoint versions and configurations |
| Mixing default and tuned results | Unfair comparison in either direction | Compare like with like, as TabArena does |
| Reading an Elo gap as an accuracy gap | Overstating practical differences | Convert Elo to an expected win rate and inspect per-dataset scores |
| Ignoring licence and hardware constraints until late | The chosen model cannot ship | Filter the shortlist by licence and hardware first |
| Assuming newer is always better on every dataset | Silent regressions after upgrades | Test upgrades on a golden set before switching |

---

## Interview Questions

<details><summary><b>Q1. Name three ways newer TFMs improved on TabPFN v2.</b></summary>

Richer synthetic priors (Mitra, TabICLv2, LimiX-2); architectures and inference engineering for scale (TabICL row embeddings, scalable softmax, reduced KV cache and row chunking, reaching about 1M rows); and real-data pretraining (Real-TabPFN, TabDPT). Also test-time compute, non-i.i.d. and multimodal support, and distillation.
</details>

<details><summary><b>Q2. When do GBDTs still beat TFMs?</b></summary>

According to BeyondArena, on grouped data and on large datasets beyond roughly 100,000 rows for current open-source TFMs. They also win when latency or cost rules out GPU inference, and they remain hard to beat when well tuned on medium and large data.
</details>

<details><summary><b>Q3. What is TabArena, and why is it called "living"?</b></summary>

A continuously maintained benchmark (NeurIPS 2025 D&B). Datasets and model implementations are curated, the public leaderboard is updated as new models appear, and flaws are fixed rather than frozen into a static benchmark.
</details>

<details><summary><b>Q4. Compare the two main TFM architecture designs.</b></summary>

Per-cell models (TabPFN v2) give every cell a token and alternate attention across rows and columns. They are expressive and equivariant to column order, but cost grows with rows × features. Row-compression models (TabICL, Kumo Tabular) first summarize each row into a fixed-size vector, then run in-context learning over rows, which scales better to large and wide tables.
</details>

<details><summary><b>Q5. What does a 200-point Elo lead mean in practice?</b></summary>

Under the Elo model, the leader is expected to win about 76% of pairwise comparisons, roughly three datasets in four. It says nothing about the size of the wins. A model can win often by tiny margins, so inspect per-dataset scores and confidence intervals before acting on it.
</details>

<details><summary><b>Q6. Two technical reports both claim first place on TabArena. How is that possible?</b></summary>

They were written at different times against different baseline versions, may use different protocols (default versus tuned, time budgets) or subsets, and are self-reported. Check the live leaderboard and the confidence intervals.
</details>

---

## References for This Chapter

Full, verified entries are in [REFERENCES.md](../REFERENCES.md). Recommended reading order:
1. TabArena, Erickson et al. 2025: [arXiv:2506.16791](https://arxiv.org/abs/2506.16791). How the field is benchmarked
2. BeyondArena, Purucker et al. 2026: [arXiv:2606.30410](https://arxiv.org/abs/2606.30410). Where TFMs still struggle
3. TabICLv2, Qu et al. 2026: [arXiv:2602.11139](https://arxiv.org/abs/2602.11139). A fully open state-of-the-art pipeline
4. Mitra, Zhang et al. 2025: [arXiv:2510.21204](https://arxiv.org/abs/2510.21204). Why priors matter
5. TabPFN-3.5 report, 2026: [arXiv:2609.17895](https://arxiv.org/abs/2609.17895). The scope of current commercial models
6. Real-TabPFN, Garg et al. 2025: [arXiv:2507.03971](https://arxiv.org/abs/2507.03971). Synthetic versus real pretraining data

**Next:** [Chapter 04: Data Engineering and Preprocessing](../04_data_engineering_and_preprocessing/README.md)
