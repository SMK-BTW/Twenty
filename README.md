# Music Recommendation on Yandex Yambda-50M: Does Audio Help?

Recommend songs a user has not heard yet, using implicit listening feedback. We compare a naive
benchmark, a course-level baseline, and two models that add Yambda's precomputed audio embeddings:

| Model | Idea |
|---|---|
| **MostPopular** (naive) | Recommend the songs with the most distinct listeners in training, skipping songs the user already heard. Same list for everyone. |
| **ItemKNN-cosine** (baseline) | Item-based k-nearest-neighbours. Songs are vectors of their listeners. Each song keeps its *k* most cosine-similar songs (`sklearn.neighbors.NearestNeighbors`, brute force). A candidate's score is the sum of its similarities to the user's songs. *k* is tuned on validation. |
| **Audio-only** (ablation) | User profile = mean audio vector of their training songs; candidates ranked by cosine similarity. Falls back to popularity when audio is missing. |
| **Hybrid** (main model) | `alpha * KNN + (1 - alpha) * audio`, each scaled to 0-1. `alpha` is tuned on validation. Falls back to KNN when audio is missing. |

## Quick start: regenerate the main results

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python make_results.py
```

`make_results.py` runs `Machine_Learning_Project.ipynb` top to bottom and rewrites everything in
`results/` (`main_table.csv`, `main_figure.png`, the error-analysis and sensitivity files, and
`experiment_log.csv`, which it starts fresh each run). It then prints the main table. Run it from
anywhere; it uses paths relative to the repository.

The first run downloads about 750 MB of listens plus the 13.8 GB audio embeddings into `data/` (cached
afterwards). The baseline pipeline takes about 10-15 min on a laptop, plus the audio steps.

Use a fresh virtual environment so the pinned versions don't clash with other projects. Pins are in
`requirements.txt` and also in the notebook's first code cell.

To work interactively instead, open `Machine_Learning_Project.ipynb` and run all cells. On Colab, use the
badge at the top of the notebook and restart the runtime once after the install cell if Colab asks.

Verified on Python 3.13 (Windows, 8 GB RAM). Results are deterministic: the models have no random steps,
ties are broken by popularity then song id, the bootstrap uses a fixed seed (0), and the exploration
sample uses `REPEATABLE (42)`.

## Pipeline

1. **Data**: `flat/50m/listens.parquet` from `yandex/yambda` on Hugging Face, pinned to revision
   `dd6f3a19…`. It has 46.5M listens, 9,238 users, 877k songs, and spans about 300 days. This is the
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
4. **adding audio**: Audio-only and Hybrid models, alpha tuning on validation, four-model comparison on test
5. **results package**: bootstrap 95% CIs and paired tests, main table and figure, error analysis, alpha sweep
   and k sensitivity, experiment log. Outputs are saved in `results/`.

Other files: `requirements.txt` (pinned versions), `make_results.py` (one-command regeneration), and the
milestone reports and slides.
