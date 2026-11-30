<div align="center">

<img src="assets/banner.svg" alt="Tabular Foundation Models: from zero-shot baselines to production scale" width="100%">

<br>

**The engineering handbook for tabular foundation models: TabPFN, TabICL, Mitra, LimiX, Kumo Tabular and the models that came before them.**
Learn the foundations, prepare for interviews, and ship to production, with every claim linked to a primary source.

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Content: CC BY 4.0](https://img.shields.io/badge/content-CC%20BY%204.0-lightgrey.svg)](LICENSE-CONTENT.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![References verified](https://img.shields.io/badge/references-88%20verified-0F766E.svg)](REFERENCES.md)
[![Facts verified](https://img.shields.io/badge/facts%20verified-Nov%202026-4F46E5.svg)](REFERENCES.md)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Readers](https://hits.sh/github.com/Parv17k/tabular-foundation-models-handbook.svg?label=readers&color=4F46E5)](https://hits.sh/github.com/Parv17k/tabular-foundation-models-handbook/)
[![GitHub stars](https://img.shields.io/github/stars/Parv17k/tabular-foundation-models-handbook?style=social)](https://github.com/Parv17k/tabular-foundation-models-handbook/stargazers)

[**Start learning**](#learning-paths) · [**Chapters**](#chapters) · [**Interview prep**](08_interview_prep/README.md) · [**Production playbook**](10_production_problems_playbook/README.md) · [**Decision guide**](cheatsheets/decision_guide.md) · [**References**](REFERENCES.md)

</div>

---

## Why this handbook

For two decades, the default answer for spreadsheet-shaped data was **gradient-boosted trees**. Deep learning transformed images, text and audio, but kept losing on tables ([Grinsztajn et al., 2022](https://arxiv.org/abs/2207.08815)).

Between 2022 and 2026 that changed. A transformer pretrained on **millions of synthetic datasets** can now learn a new table *in a single forward pass*, with no training and no hyperparameter search. On small and medium tables, it is often the strongest model you can run. In *Nature*, TabPFN v2 outperformed "an ensemble of the strongest baselines tuned for 4 h" **in 2.8 seconds** ([Hollmann et al., 2025](https://doi.org/10.1038/s41586-024-08328-6)).

The knowledge needed to use these models well is scattered across papers, READMEs and technical reports. This handbook brings it together in one place, in a consistent format, from first principles to production:

<table>
<tr>
<td width="33%" valign="top">

### Understand
How in-context learning, priors and Prior-Data Fitted Networks work, explained from the basics with diagrams, analogies and a PFN you build yourself in about 150 lines.

</td>
<td width="33%" valign="top">

### Evaluate
How to compare models honestly: leakage, production-matching splits, proper scoring rules, calibration, conformal prediction and interpretability.

</td>
<td width="33%" valign="top">

### Ship
Serving patterns, distillation, monitoring, security, licensing, and a playbook of production failures drawn from industry engineering practice.

</td>
</tr>
</table>

---

## What is a tabular foundation model?

<p align="center"><img src="assets/icl_vs_classic.svg" alt="Classic training compared with in-context learning" width="100%"></p>

A classic model **learns from your data** by running hundreds of optimization steps. A tabular foundation model was trained once, by its authors, to **learn how to learn**. You give it your labelled rows and the rows you want predicted, and it returns predictions in one forward pass.

```python
from tabicl import TabICLClassifier       # or: from tabpfn import TabPFNClassifier

clf = TabICLClassifier()                  # no hyperparameters to tune
clf.fit(X_train, y_train)                 # stores your data as context, no gradient steps
proba = clf.predict_proba(X_test)         # one forward pass of a pretrained transformer
```

Same scikit-learn API, a very different engine. [Chapter 02](02_tabpfn_and_in_context_learning/README.md) explains exactly what happens inside.

---

## Learning paths

<p align="center"><img src="assets/roadmap.svg" alt="Learning roadmap of the handbook" width="100%"></p>

| You are | Suggested route | Time |
|---|---|---|
| **New to tabular ML** | 01, 02, 04, then the [decision guide](cheatsheets/decision_guide.md) | A weekend |
| **Preparing for interviews** | 01, 02, 03, 06, then [08 Interview prep](08_interview_prep/README.md) | One week, one hour a day |
| **Data scientist adopting TFMs** | 02, 04, 05, 06, 09 | Two days |
| **ML or MLOps engineer shipping to production** | 02 (skim), 05, 07, 10 | Two days |
| **Engineering or product lead** | 03, 09, 10, and the decision guide | An afternoon |
| **Researcher** | 02, 03, 05, and the [references](REFERENCES.md) | Ongoing |

---

## Chapters

Every chapter follows the same structure, so you always know where you are: **Summary → concepts (basics, how it works, example, in practice, source) → runnable code → common pitfalls → interview questions → references.**

| # | Chapter | You will learn to |
|---|---|---|
| 01 | [Tabular foundations](01_tabular_foundations/README.md) | Explain why trees dominated tables, how gradient boosting works, and build an honest baseline |
| 02 | [TabPFN and in-context learning](02_tabpfn_and_in_context_learning/README.md) | Explain attention, in-context learning, PFNs and priors, and build a tiny PFN from scratch |
| 03 | [The modern tabular landscape](03_the_modern_tabular_landscape/README.md) | Compare TabPFN-3.5, TabICLv2, Mitra-v2, LimiX-2, Kumo Tabular and GBDTs, read Elo-based leaderboards critically, and measure three model generations yourself |
| 04 | [Data engineering and preprocessing](04_data_engineering_and_preprocessing/README.md) | Prevent leakage, choose splits that match production, and curate the context |
| 05 | [Overcoming scale limits](05_overcoming_scale_limits/README.md) | Handle large, wide and many-class problems with caching, retrieval, subsampling, fine-tuning and distillation |
| 06 | [Evaluation, interpretability and tuning](06_evaluation_interpretability_and_tuning/README.md) | Benchmark fairly, check calibration, add conformal guarantees and explain predictions |
| 07 | [Production and MLOps at scale](07_production_and_mlops_at_scale/README.md) | Version, serve, distill, monitor and secure TFMs, and stay license-compliant |
| 08 | [Interview prep](08_interview_prep/README.md) | Answer 46 graded questions from junior to staff level, structure system-design answers, and solve 4 coding exercises |
| 09 | [Industry applications](09_industry_applications/README.md) | Recognize where TFMs create value in products, measure it in money rather than AUC, and deploy responsibly |
| 10 | [Production problems playbook](10_production_problems_playbook/README.md) | Diagnose and fix 13 common production failures (two specific to TFMs), with sources from industry engineering practice |

Supporting material: [Decision guide](cheatsheets/decision_guide.md) · [Glossary](GLOSSARY.md) · [Verified references](REFERENCES.md)

---

## Inside the handbook

<table>
<tr>
<td width="50%" valign="top">
<img src="assets/pfn_pipeline.svg" alt="PFN pipeline" width="100%">
<p align="center"><b>How a PFN is built</b><br><sub>Chapter 02: priors, synthetic data, approximate Bayesian inference</sub></p>
</td>
<td width="50%" valign="top">
<img src="assets/two_way_attention.svg" alt="Two-way attention" width="100%">
<p align="center"><b>TabPFN v2's two-way attention</b><br><sub>Chapter 02: per-cell representations, row and column attention</sub></p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="assets/timeline.svg" alt="Timeline" width="100%">
<p align="center"><b>From 1,000 to 1,000,000 rows</b><br><sub>Chapter 03: five years of tabular foundation models</sub></p>
</td>
<td width="50%" valign="top">
<img src="assets/production_architecture.svg" alt="Production architecture" width="100%">
<p align="center"><b>TFMs in production</b><br><sub>Chapter 07: artifacts, serving patterns, the refresh loop</sub></p>
</td>
</tr>
</table>

---

## Which model should I start with?

<p align="center"><img src="assets/decision_flow.svg" alt="Decision flow for choosing a tabular model" width="100%"></p>

This is a starting heuristic, not a rule. The row thresholds reflect stated model limits and the [BeyondArena](https://arxiv.org/abs/2606.30410) finding that open-source TFMs are "competitive or excel on datasets up to 100k rows, while traditional tree-based and deep learning models still dominate on grouped or large data." The full version, with license and latency considerations, is in the [decision guide](cheatsheets/decision_guide.md).

---

## Results you can reproduce on a laptop

All numbers below come from the handbook's own scripts, run on an Apple M1 CPU. They are illustrative single runs, not benchmarks.

| Experiment | Script | Result |
|---|---|---|
| TFM vs. early-stopped GBDT, no tuning | [`02/.../01_first_tfm.py`](02_tabpfn_and_in_context_learning/code/01_first_tfm.py) | Log loss **0.063** (TabICL) vs. 0.149 (GBDT) |
| A PFN built from scratch, about 2.5 minutes of pretraining | [`02/.../03_tiny_pfn_from_scratch.py`](02_tabpfn_and_in_context_learning/code/03_tiny_pfn_from_scratch.py) | 0.862 accuracy on 30 unseen datasets, with zero gradient steps |
| The wrong split inflates scores | [`04/.../02_split_strategies.py`](04_data_engineering_and_preprocessing/code/02_split_strategies.py) | Random split overstates TFM AUC by **+0.19** on grouped data |
| Leakage creates signal from noise | [`04/.../01_leakage_demo.py`](04_data_engineering_and_preprocessing/code/01_leakage_demo.py) | AUC **0.87** on a pure-noise target; 0.50 when done correctly |
| A KV cache for online serving | [`05/.../04_kv_cache_speedup.py`](05_overcoming_scale_limits/code/04_kv_cache_speedup.py) | About **21×** faster repeated predictions, identical outputs |
| Retrieval chooses better context | [`05/.../03_retrieval_context.py`](05_overcoming_scale_limits/code/03_retrieval_context.py) | AUC 0.949 → **0.968** at the same context budget |
| Well-calibrated regression intervals | [`06/.../04_regression_uncertainty.py`](06_evaluation_interpretability_and_tuning/code/04_regression_uncertainty.py) | 80% intervals cover **77.9%** (TFM) vs. 60.8% (GBDT quantile models) |
| AUC is not profit | [`09/.../01_decision_value.py`](09_industry_applications/code/01_decision_value.py) | Calibrated TFM captures **95%** of oracle campaign profit; uncalibrated GBDT 65% |
| One model, many tenants | [`09/.../02_many_small_datasets.py`](09_industry_applications/code/02_many_small_datasets.py) | One TFM beats 20 per-tenant GBDTs: mean AUC **0.823** vs 0.781 |
| Model generations improve | [`03/.../01_model_generations.py`](03_the_modern_tabular_landscape/code/01_model_generations.py) | TabICL v1 → v2 cuts log loss by **32%** on a hard task |
| Conformal guarantees hold | [`06/.../02_calibration_and_conformal.py`](06_evaluation_interpretability_and_tuning/code/02_calibration_and_conformal.py) | Target 90% coverage, observed **90.3%** |
| Distillation for latency | [`07/.../01_distill_to_gbdt.py`](07_production_and_mlops_at_scale/code/01_distill_to_gbdt.py) | About **130×** faster student; accuracy trade-off reported honestly |

---

## Quickstart

```bash
git clone https://github.com/Parv17k/tabular-foundation-models-handbook.git
cd tabular-foundation-models-handbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python 02_tabpfn_and_in_context_learning/code/01_first_tfm.py
```

Scripts use the `# %%` cell format: they open as notebooks in VS Code, PyCharm and Jupyter (via [jupytext](https://jupytext.readthedocs.io/)) and also run as plain scripts. They default to TabICL (BSD-3-Clause, weights download automatically). Set `HANDBOOK_TFM=tabpfn` to use TabPFN, which asks you to accept its license on first use ([Chapter 02 §8](02_tabpfn_and_in_context_learning/README.md)).

---

## Editorial standards

This field moves monthly, and a handbook is only useful if it can be trusted.

1. **Primary sources only.** Peer-reviewed papers, arXiv preprints, official repositories and documentation, and engineering write-ups from organizations that operate ML at scale.
2. **Every arXiv reference was checked** against the arXiv API for title and authors; DOIs were checked against Crossref.
3. **Self-reported results are labelled as such.** A technical report claiming state of the art is a claim, not a consensus. [Chapter 03 §5](03_the_modern_tabular_landscape/README.md#5-reading-leaderboards-critically) explains how to read them.
4. **Dated facts carry dates.** Model limits and licenses are snapshots as of November 2026.
5. **Code is tested.** Scripts run on a laptop CPU unless marked as needing a GPU, and a release-test suite runs with `pytest`.

> [!IMPORTANT]
> Before relying on a model limit or license in production, check the linked official source. If something has changed, please open an issue or pull request.

---

## Repository layout

```
tabular-foundation-models-handbook/
├── README.md
├── 01_tabular_foundations/                  ├── 06_evaluation_interpretability_and_tuning/
├── 02_tabpfn_and_in_context_learning/       ├── 07_production_and_mlops_at_scale/
├── 03_the_modern_tabular_landscape/         ├── 08_interview_prep/
├── 04_data_engineering_and_preprocessing/   ├── 09_industry_applications/
├── 05_overcoming_scale_limits/              ├── 10_production_problems_playbook/
├── cheatsheets/      decision guide         ├── assets/   diagrams (+ src/ generator)
├── common/           shared helpers         ├── GLOSSARY.md · REFERENCES.md
└── requirements.txt · pyproject.toml        └── CONTRIBUTING.md · CITATION.cff
```

---

## Contributing

Corrections, new benchmark results, new models and translations are welcome. Corrections take priority over new content. Every pull request that adds a factual claim must include its primary source. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If this handbook helps your work or teaching, please cite it using [CITATION.cff](CITATION.cff), and cite the original papers you rely on, listed in [REFERENCES.md](REFERENCES.md).

## Support the project

If you find the handbook useful, **star the repository** so others can find it, and share the chapter that helped you most. Corrections and contributions are the most valuable support of all.

## Disclaimer

This is an independent educational resource. It is not affiliated with or endorsed by any model provider. Model names belong to their respective owners. Read each model's license before commercial use. Nothing here is legal advice.
