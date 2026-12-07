# Does Sound Help? Audio + Listening History for Music Recommendation (Yandex Yambda-50M)

## 1. Project Summary

We recommend songs a user has **never heard before**, using implicit listening history from Yandex's
Yambda-50M dataset, and test whether adding pre-computed audio embeddings to a listening-history
recommender (ItemKNN) improves recommendations. We compare a naive MostPopular benchmark, an ItemKNN
baseline, an Audio-only model and a KNN + audio Hybrid. The Hybrid gives a small improvement over ItemKNN
(NDCG@10 0.0315 vs 0.0299 on the test set, overlapping 95% bootstrap CIs) and recommends from more of the
catalog (coverage@10 14.6% vs 11.7%); audio alone performs poorly.

| Model | Idea |
|---|---|
| **MostPopular** (naive) | Recommend the songs with the most distinct listeners in training, skipping songs the user already heard. Same list for everyone. |
| **ItemKNN-cosine** (baseline) | Item-based k-nearest-neighbours. Songs are vectors of their listeners. Each song keeps its *k* most cosine-similar songs (`sklearn.neighbors.NearestNeighbors`, brute force). A candidate's score is the sum of its similarities to the user's songs. *k* is tuned on validation. |
| **Audio-only** | Each user's audio profile is the average of the Yambda audio embeddings of their training songs. Candidates are scored by cosine similarity to that profile. Songs without audio fall back to popularity. |
| **Hybrid** | `alpha * ItemKNN + (1 - alpha) * Audio`, with both scores scaled per user. *alpha* is tuned on validation (best: 0.5). Songs without audio fall back to ItemKNN. |

The audio embeddings are pre-computed by Yandex and shipped with Yambda; no audio model is trained here.

## 2. Environment Setup

* **Python 3.10–3.13.** Python 3.14 is not supported: the pinned scientific packages have no 3.14 builds.
* **Tested on:** Python 3.10 on Windows (8 GB RAM) and Python 3.13 on Google Colab (free tier).
* **Disk:** about 15 GB free for a local run (see Data Setup). Colab needs no local disk.

**Option A (recommended for graders): Google Colab.** Nothing to install. Open the notebook with the Colab
badge at the top of `Machine_Learning_Project.ipynb`; the first cell installs the pinned versions.

**Option B: local install.**

```bash
git clone https://github.com/SMK-BTW/Twenty.git
cd Twenty
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Package versions are pinned in `requirements.txt` and in the notebook's first cell.

## 3. Data Setup

* **Source:** [`yandex/yambda`](https://huggingface.co/datasets/yandex/yambda) on Hugging Face, pinned to
  revision `dd6f3a19eef5866e346c3270e098baa641a44948`. Files used: `flat/50m/multi_event.parquet` (exploration),
  `flat/50m/listens.parquet` (about 750 MB) and `embeddings.parquet` (audio embeddings, about **13.8 GB**).
* **License:** Apache-2.0. Paper: *Yambda-5B: A Large-Scale Multi-modal Dataset for Ranking and Retrieval*,
  arXiv:2505.22238 (2025).
* **Download:** automatic. The notebook downloads every file from Hugging Face on the first run into
  `data/raw/` (git-ignored) and reuses it afterwards. Nothing has to be downloaded or prepared manually.

## 4. Main Result Regeneration

**Colab:** **Runtime > Run all**. Once the first (install) cell finishes, **Runtime > Restart session**, then
**Runtime > Run all** again. The restart is required even if Colab doesn't ask: Colab preloads a newer numpy,
and without a restart the pinned scipy fails with `module 'numpy' has no attribute '_no_nep50_warning'`.

**Local (one command)**, after the install above:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Machine_Learning_Project.ipynb
```

* **Random seeds:** the only random steps are the exploration sample (`REPEATABLE (42)`) and the bootstrap
  confidence intervals (`np.random.default_rng(0)`). Everything else is deterministic.
* **Expected runtime:** EXPECTED_RUNTIME
* **Output files** (written to `results/`):
    * `main_table.csv`, `main_figure.png`: main comparison with 95% bootstrap CIs
    * `error_by_activity.csv`, `error_by_song_type.csv`: error analysis
    * `alpha_sweep.csv`, `alpha_sweep.png`, `k_sensitivity.csv`: sensitivity and ablation
    * `experiment_log.csv`: log of every run (appended to on each run)

## 5. Expected Output

A successful run should print this table (test set, 95% bootstrap CIs) and write it to `results/main_table.csv`:

| Model | NDCG@10 | Recall@10 | HitRate@10 | Coverage@10 |
|---|---|---|---|---|
| MostPopular | 0.0151 [0.0136, 0.0166] | 0.0067 [0.0057, 0.0079] | 0.0878 [0.0814, 0.0943] | 0.23% |
| ItemKNN (k=20) | 0.0299 [0.0280, 0.0320] | 0.0116 [0.0104, 0.0130] | 0.1733 [0.1651, 0.1826] | 11.69% |
| Audio-only | 0.0096 [0.0087, 0.0106] | 0.0033 [0.0027, 0.0039] | 0.0771 [0.0708, 0.0835] | 24.18% |
| **Hybrid** (alpha=0.5) | **0.0315** [0.0296, 0.0337] | **0.0122** [0.0109, 0.0137] | **0.1794** [0.1708, 0.1884] | 14.61% |

Results are deterministic on a given machine, but fixed seeds don't guarantee bit-identical results across
hardware and math libraries. On Colab, metrics matched this table to within 0.0001 (e.g. Hybrid NDCG@10 0.0316),
with the same conclusions.

## Pipeline

1. **Data**: `flat/50m/listens.parquet` from `yandex/yambda` on Hugging Face, pinned to revision
   `dd6f3a19eef5866e346c3270e098baa641a44948`. It has 46.5M listens, 9,238 users, 877k songs, and spans about 300 days. This is the
   listen-only subset of `multi_event.parquet`, which the exploration notebook used.
2. **Cleaning** (DuckDB): keep listens with `played_ratio_pct > 50`. Collapse to one row per
   (user, song), timestamped at the user's **first** such listen. The result is 9.0M pairs.
3. **Split**: a **global temporal split**. One cutoff applies to everyone, so no future data leaks
   into training.
   ```
   |-------------- inner train --------------|gap|-- val (7d) --|gap|-- test (7d) --|
   ```
    * Tuning: inner train → val, used to choose KNN's *k* by NDCG@10.
    * Final: inner train + val → test. These are the reported numbers.
    * Gap = 30 minutes, so sessions don't cross a cutoff (same idea as the Yambda paper).
    * Because pairs are first listens, every held-out pair is a song **new** to that user.
4. **Catalog**: songs with at least 20 distinct listeners *in the training window* (computed after
   the split to avoid leakage).
5. **Evaluation**: users with at least 1 training song and at least 1 test song. Metrics are
   Precision, Recall, NDCG, and HitRate @10 and @50, plus catalog coverage. Held-out songs outside the
   catalog count as misses. The split cell prints their share, which is an upper bound on achievable
   recall.

## Layout

The code is in `Machine_Learning_Project.ipynb`; `make_results.py` runs it end to end.

1. **setup**: pinned installs
2. **initial exploration (proposal)**: 100k-row sample of `multi_event.parquet` (seeded), event types, cleaning, `validate_recommendations`
3. **baseline pipeline**: data, split, models, metrics and validation, tuning, baseline table, diagnostics
4. **audio models**: load the Yambda embeddings, Audio-only and Hybrid scoring, alpha tuning on validation, 4-model comparison
5. **results**: experiment log, bootstrap CIs, main table and figure, error analysis, sensitivity/ablation, results package

Other files:

* `requirements.txt`: pinned package versions.
* `results/`: every table and figure used in the report. These are **committed** to the repo, so they can be
  read without running anything; running the notebook overwrites them with freshly generated copies.
  `experiment_log.csv` is appended to on each run.
* `data/`: downloaded data, created on first run and not committed.
