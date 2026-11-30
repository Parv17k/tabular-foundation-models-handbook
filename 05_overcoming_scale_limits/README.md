# Chapter 05 · Overcoming Scale Limits

> **Summary**
> 1. A TFM's cost is dominated by **attention over the context** (the training rows). The context-to-context part grows roughly with the square of the number of context rows. The query-to-context part grows linearly.
> 2. There are three kinds of remedy: **use a model built for scale**, **choose a smaller or better context** (subsampling, retrieval, compression), or **change the model** (fine-tuning, distillation).
> 3. At large scale, always compare against a tuned GBDT at the same data size. Trees are often equally accurate and far cheaper ([BeyondArena](https://arxiv.org/abs/2606.30410)).

**Prerequisites:** [Chapter 02](../02_tabpfn_and_in_context_learning/README.md). **Reading time:** about 75 minutes.

---

## 1. Where the cost comes from

**The basics.** Attention compares elements in pairs ([Chapter 02 §1](../02_tabpfn_and_in_context_learning/README.md)). If the context has *n* rows, comparing every row with every other row takes about *n²* operations. Doubling the training set therefore roughly quadruples that part of the work.

**How it works.** Let *n* be the context rows, *q* the query rows and *m* the features. Approximate attention terms per layer:

| Architecture | Main terms | Intuition |
|---|---|---|
| One token per row (TabPFN v1; the tiny PFN in Chapter 02) | n² + q·n | Rows attend to rows |
| One token per cell with two-way attention (TabPFN v2 family) | m·(n² + q·n) across rows, plus (n + q)·m² across features | Row attention is repeated for every feature, and feature attention for every row |
| Row embedding first, then ICL (TabICL) | An embedding stage, then n² + q·n over fixed-width row vectors | Each row is compressed before the expensive step |

These are rough terms for intuition, not exact operation counts for any release. Memory-efficient attention kernels keep *memory* close to linear, but compute still grows with these terms.

**Example.** `code/01_scaling_profile.py` times predictions for 500 queries while the context grows from 500 to 8,000 rows. On an M1 CPU with TabICL, time grew 1.4× to 2.2× per doubling over this range: fixed overheads and linear terms still dominate at these sizes. Growth becomes steeper at larger contexts.

**In practice.** Two consequences follow:
- **The context is the expensive axis.** Reducing or selecting context rows is the most effective lever.
- **Queries are cheaper and can reuse work.** Because test rows attend only to the context, the context's attention keys and values can be computed once and stored. This is the **KV cache** (§1.1).

### 1.1 The KV cache

**The basics.** In every attention layer, each context row is turned into a *key* (what it contains) and a *value* (what it passes on). Without a cache, these are recomputed on every `predict` call. With a cache, they are computed once during `fit` and stored.

**How it works.** Because test rows attend to context rows but never the reverse, the context's keys and values do not depend on the queries. They are the same for every request, so the model can store them and reuse them. TabPFN exposes this as `fit_mode="fit_with_cache"`, TabICL as `kv_cache=True`.

**Example.** A librarian who re-reads the whole catalogue for every visitor is slow. One who indexes the catalogue once at opening time answers each visitor quickly, at the cost of shelf space for the index. `code/04_kv_cache_speedup.py` measures this with TabICL, a 5,000-row context and ten request batches of 100 rows (M1 CPU):

| Setting | `fit` | 10 prediction batches | Per batch |
|---|---|---|---|
| No cache | 0.7 s | 45.6 s | 4,559 ms |
| `kv_cache=True` | 4.3 s | 2.2 s | **215 ms (about 21× faster)** |

Cached and uncached probabilities differed by at most 1.4 × 10⁻⁵. The work moves into `fit`, which an online service pays once at start-up.

**Estimating cache memory.** A standard transformer stores, for every cached token, one key and one value vector per layer:

```
KV cache bytes ≈ 2 (key + value) × layers × cached tokens × hidden size × bytes per number
```

The number of *cached tokens* depends on the architecture. It is about *n* for models that use one token per row or compress rows first (TabICL), and about *n × m* for per-cell models (TabPFN v2 family). As a purely illustrative calculation with made-up but typical sizes (12 layers, hidden size 192, 16-bit numbers), a per-cell model caching 100,000 rows × 50 features (5 million tokens) would need about 2 × 12 × 5,000,000 × 192 × 2 bytes ≈ **46 GB**. A row-token model with the same settings would need about 0.9 GB. This is why newer releases invest in smaller caches: TabPFN-3 reports a "reduced KV cache", and TabPFN offers int8 and fp8 cache precision (§2.4). Check your model's documentation for its real layer count and hidden size.

**In practice.** Enable the cache for online services and repeated scoring on a fixed context. Leave it off for one-off batch jobs, where it only adds memory.

---

## 2. Choosing a remedy

<p align="center"><img src="../assets/scale_toolbox.svg" alt="Toolbox of techniques for scaling tabular foundation models" width="900"></p>

### 2.1 More rows than the model handles comfortably

**Scale-ready checkpoints.**
*The basics:* newer models were designed for large contexts. *How it works:* TabICL compresses rows before ICL and handles 500K rows; TabICLv2 generalizes "to million-scale datasets under 50 GB GPU memory"; TabPFN-3 reaches 1M rows on one H100 through a reduced KV cache and row chunking; Kumo Tabular scales "up to 150M cells". *In practice:* these need GPU memory and may carry license restrictions ([Ch. 07 §6](../07_production_and_mlops_at_scale/README.md)), and accuracy at your data size must still be validated.

**Subsample-and-ensemble.**
*The basics:* fit several copies of the TFM, each on a different random subset of rows, and average their predictions. This is bagging ([Breiman, 2001](https://doi.org/10.1023/A:1010933404324)) applied to the context. *How it works:* stratified sampling keeps class proportions and guarantees rare classes appear in every subset. *Evidence:* TabZilla found TabPFN v1 outperformed all other algorithms on average "even when randomly sampling 3000 training datapoints" ([McElfresh et al., 2023](https://arxiv.org/abs/2305.02997)). *Example:* see `code/02_subsample_ensemble.py` and the results below.

**Retrieval of local contexts.**
*The basics:* instead of one global context, give each query its *nearest* training rows. *How it works:* a nearest-neighbour index finds the k closest training rows to each query (on standardized features), and the TFM predicts from that local context. *Evidence:* LoCalPFN combined kNN retrieval with fine-tuning and reported a new state of the art on 95 TabZilla datasets, "even with respect to tuned tree-based models" ([Thomas et al., 2024](https://arxiv.org/abs/2406.05207)). TabDPT also builds retrieval into training ([Ma et al., 2024](https://arxiv.org/abs/2410.18164)). *Analogy:* asking a local expert rather than a national survey. Nearby cases are often more informative than a random sample of all cases. *In practice:* each query batch gets its own context, so caching helps less.

**Context compression.**
*The basics:* learn a small, synthetic context that summarizes a large dataset. *Evidence:* TuneTables optimizes fewer than 5% of TabPFN's parameters and outperformed CatBoost on average across 98 datasets ([Feuer et al., NeurIPS 2024](https://arxiv.org/abs/2402.11137)). *In practice:* it requires gradient training, which removes some of the "no training" convenience.

**Fine-tuning.**
*The basics:* update the TFM's weights on your dataset. *Evidence:* fine-tuning lets ICL transformers form complex decision boundaries, which "regular neural networks do not have" ([den Breejen et al., 2024](https://arxiv.org/abs/2405.13396)). TabICL ships `FinetunedTabICLClassifier` and `FinetunedTabICLRegressor`, and TabPFN supports fine-tuning. *In practice:* there is a risk of overfitting on small data, and you now own a trained model that must be versioned and revalidated.

*When fine-tuning is worth it:*

| Situation | In-context use | Fine-tuning |
|---|---|---|
| Small dataset (well inside the checkpoint's range) | Usually best: no overfitting risk, no training | Little to gain; high overfitting risk |
| Large dataset (beyond the comfortable context size) | Leaves data unused, or needs subsampling or retrieval | Can use all the data |
| Data unlike the prior (unusual distributions, domain structure) | May underperform a tuned GBDT | Adapts the model to your domain |
| Many related datasets (per region or tenant) | One model, swap the context | One fine-tune can serve all of them, if they share structure |
| Team cannot own a training pipeline | Preferred | Adds versioning, retraining and revalidation burden |

**Distillation.**
*The basics:* train a small, fast model to imitate the TFM. *Evidence:* TabPFN-2.5 includes a distillation engine to "a compact MLP or tree ensemble" ([Grinsztajn et al., 2025](https://arxiv.org/abs/2511.08667)). *In practice:* it addresses inference cost rather than context size. See [Chapter 07 §3](../07_production_and_mlops_at_scale/README.md).

### 2.2 Wide tables (many features)

**The basics.** Each checkpoint was pretrained on tables up to a certain width. Beyond that, accuracy may fall even if the code runs.

| Remedy | Details |
|---|---|
| Check the checkpoint's range | TabPFN v2: ≤500 features; 2.5: ≤2,000; 3.5: up to 20,000 (README). TabICLv2 was pretrained on up to 100 columns, and its README notes performance "can degrade when going much beyond 100 features" |
| Supervised feature selection inside CV | Mutual information, L1-regularized models or GBDT importance, fitted inside each fold to avoid leakage |
| Feature-subsampling ensembles | Members see different random feature subsets. TFMs already permute features internally across ensemble members |
| Specialized checkpoints | TabPFN-Wide uses continued pretraining on a custom prior and "seamlessly scales beyond 30,000 categorical and continuous features" for omics-style data ([Kolberg et al., 2025](https://arxiv.org/abs/2510.06162)) |

### 2.3 Many classes

**The basics.** TabPFN v2 predicts at most 10 classes natively ([*Nature* paper](https://doi.org/10.1038/s41586-024-08328-6)).

**How it works.** A *decomposition wrapper* splits a problem with many classes into several problems of at most 10 classes, for example with error-correcting output codes, and combines the results (`tabpfn-extensions`, module `many_class`). TabICL supports many classes natively (`support_many_classes=True`). Mitra-v2 reports ranking first on tasks with more than ten classes, despite pretraining on at most ten ([Tao et al., 2026](https://arxiv.org/abs/2609.04540)).

### 2.4 Latency and memory engineering

**The basics.** Inference settings trade accuracy, speed and memory. The defaults are rarely optimal for production.

| Setting | TabPFN (Nov 2026 API) | TabICL (Nov 2026 API) |
|---|---|---|
| Cache the context | `fit_mode="fit_with_cache"` | `kv_cache=True` |
| Split large test sets into chunks | Automatic; `TABPFN_MAX_BATCHED_TEST_ROWS` (default 32,768) | `batch_size` |
| Lower-precision cache | `kv_cache_precision` in {"int8", "fp8", "adaptive"} | `use_amp` |
| Move memory off the GPU | `kv_cache_on_host`, `memory_saving_mode` | `offload_mode`, `disk_offload_dir` |
| Ensemble size (accuracy versus speed) | `n_estimators` (default `"auto"`) | `n_estimators` (default 8) |
| Exact reproducibility | `inference_precision=torch.float64` makes each prediction exactly independent of the batch it is in (per the docstring) | `random_state` |

---

## 3. Hands-on

```bash
python 05_overcoming_scale_limits/code/01_scaling_profile.py      # time vs context size
python 05_overcoming_scale_limits/code/02_subsample_ensemble.py   # bagged TFM on 40,000 rows
python 05_overcoming_scale_limits/code/03_retrieval_context.py    # kNN-retrieved local contexts
python 05_overcoming_scale_limits/code/04_kv_cache_speedup.py     # cached vs uncached repeated prediction
```

Scripts `02` and `03` contain reusable, scikit-learn-compatible wrappers (`SubsampleEnsembleClassifier`, `RetrievalContextClassifier`) that work with any TFM or classifier.

**Reference run** (Apple M1 CPU, TabICL with `n_estimators=2`, synthetic data, one seed; illustrative, not a benchmark):

| Script | Setting | ROC AUC | Wall time |
|---|---|---|---|
| 02 | HistGBDT on all 40,000 rows | 0.9776 | 3.7 s |
| 02 | TabICL, one stratified 2K subsample | 0.9848 | 2.9 s |
| 02 | TabICL, 4 × 2K subsample-ensemble | 0.9873 | 10.8 s |
| 03 | TabICL, global random 3K context | 0.9486 | 3.0 s |
| 03 | TabICL, kNN-retrieved local contexts (k = 100) | **0.9683** | 16.0 s |

Two observations. On this problem, a TFM using only 5% of the rows already matched the full-data GBDT. And with the same context budget, *choosing which rows to show* (retrieval) improved AUC substantially.

`code/04_kv_cache_speedup.py` reproduces the KV-cache measurement in §1.1.

---

## Common Pitfalls

| Pitfall | Remedy |
|---|---|
| Setting `ignore_pretraining_limits=True` and assuming accuracy holds | It removes a guardrail, not a limitation. Validate against a GBDT |
| Retrieval on unscaled features | Large-unit columns dominate distances. Standardize features for retrieval only |
| Subsampling without stratification | Rare classes vanish from the context. Stratify, with a minimum per class |
| Timing the first call | It includes weight loading and warm-up. Warm up, then measure |
| Benchmarking at 10K rows and deploying at 1M | Re-benchmark at the deployment size |

---

## Interview Questions

<details><summary><b>Q1. Why is the number of training rows the expensive dimension for a TFM?</b></summary>

Training rows form the context. Context-to-context attention grows roughly with the square of the number of context rows, and per-cell architectures repeat it for every feature. Queries attend only to the context (linear in the number of queries) and can reuse cached keys and values.
</details>

<details><summary><b>Q2. You have 2 million rows and a TFM designed for 10,000. What are your options?</b></summary>

Start with a tuned GBDT, which at this size is likely competitive and much cheaper. Then try a scale-ready TFM on a GPU with chunking and KV caching; subsample-ensembles or kNN-retrieved contexts with the smaller model; fine-tuning or context compression; and distilling the best TFM into a GBDT or MLP for serving. Decide on validated accuracy, latency and cost.
</details>

<details><summary><b>Q3. Beyond saving compute, why can retrieval improve accuracy?</b></summary>

It gives each query a local context of relevant neighbours, which can capture local decision boundaries better than one global sample. LoCalPFN combined retrieval with fine-tuning and outperformed tuned tree models on TabZilla datasets.
</details>

<details><summary><b>Q4. How do you handle 50 classes with a 10-class TFM?</b></summary>

Use a decomposition wrapper such as error-correcting output codes (tabpfn-extensions `many_class`), or a model that supports many classes natively (TabICL; Mitra-v2 reports strong many-class results).
</details>

<details><summary><b>Q5. Your online service is slow because every request re-reads a 5,000-row context. What do you change?</b></summary>

Enable the KV cache (TabPFN `fit_mode="fit_with_cache"`, TabICL `kv_cache=True`), so the context is processed once at start-up and each request only processes its query rows. In this chapter's measurement that cut per-batch latency about 21-fold. Also micro-batch requests and confirm the extra memory fits on the device.
</details>

<details><summary><b>Q6. Why does a per-cell model need much more cache memory than a row-embedding model?</b></summary>

The cache stores keys and values per token. A per-cell model has a token for every cell (rows × features), a row-embedding model roughly one per row. With 50 features, that is about 50 times more cached tokens, and memory grows proportionally. That is why cache size reduction and lower-precision caches matter for scaling.
</details>

<details><summary><b>Q7. When would you fine-tune a TFM instead of using it in context?</b></summary>

When the dataset is larger than the comfortable context size, when your data differs systematically from the prior, or when one fine-tuned model can serve many related datasets, and when your team can own the training pipeline and its revalidation. For small datasets, in-context use is usually better and avoids overfitting.
</details>

---

**Next:** [Chapter 06: Evaluation, Interpretability and Tuning](../06_evaluation_interpretability_and_tuning/README.md)
