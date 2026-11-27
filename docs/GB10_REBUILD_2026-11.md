# GB10 Rebuild — November 2026

Record of moving Kairos to the Acer Veriton GN100 (NVIDIA GB10 Grace Blackwell)
and rebuilding it from scratch: what was broken, how it was fixed, what was
decided and why, verified results, and what is still open.

For *how to run things now*, see `CLAUDE.md` (this repo) and
`~/projects/quant/CLAUDE.md` (workspace). This document is the history behind them.

## Summary

- **Why the move:** model experiments ran out of memory on the 64 GB laptop. The
  GB10 has ~128 GB of memory shared by CPU and GPU.
- **Starting point:** a fresh clone with no database, no environment and no
  trained models.
- **End state (2026-11-26):**
  - A full SHARADAR history of 14 tables loaded from Nasdaq's bulk exporter.
  - All 7 pipeline phases passing on a fresh database.
  - Models retrained on the GPU.
  - A shared, read-only Parquet base layer for all quant repos.
  - The repo moved into the `~/projects/quant/` workspace, next to the new
    `quant-ranker` repo.
- **Mode:** research/training. No rebalancing or trading was run.

## 1. Environment

| Decision | Why |
|---|---|
| No conda; `uv` + `.venv` | The machine is aarch64 and had no conda. `uv` installs fast and can fetch Python 3.11. |
| Python 3.11, numpy<2, pandas<3, DuckDB 1.x | These match what the code was built on (`conda_env.yaml` pinned 3.11 and numpy<2). The rule when reviving a project is to match old versions first and upgrade deliberately later. |
| `requirements.txt` built from actual imports | The old conda env listed packages nothing uses (torch, prophet, polars, lightgbm, …) and missed packages the code needs (`alpaca-trade-api`, `pandas_market_calendars`). |
| **Exception:** XGBoost 3.x | XGBoost 2.x aarch64 wheels have **no CUDA**; 3.x wheels do. On a 1M×100 test, 3.x trained in 3.9 s on the GPU versus 13.2 s on the CPU. |
| `pyarrow>=15,<21` | pandas needs pyarrow to write Parquet. pyarrow 21+ requires numpy 2 but doesn't declare it, so a resolver installs it anyway and import fails. |
| `.gitignore`: `!requirements.txt` | The repo ignores `*.txt`, which hid the requirements file from git. |

## 2. Data rebuild

### What went wrong first
An earlier attempt, with a different model, spent a night failing. The symptoms
were:
- Cursor pagination failing with HTTP 500.
- Single calls capped at 10,000 rows.
- A conclusion that "curl works, Python requests doesn't", which was wrong.

The real causes:
- **SHARADAR is now on Nasdaq's "big data backend".** The cursor IDs decode to a
  Trino gateway. Cursor pagination through it dies after 1–2 pages. Nasdaq's
  Tables API docs say to use the exporter (`qopts.export=true`) for these
  datasets regardless of size.
- **The export actually worked in that attempt.** The code requested the CSV
  form, parsed the reply as JSON and crashed. It also expected status `"Fresh"`,
  but the API returns lowercase `fresh`.
- **Why it "used to work":** the original database was seeded from full-table
  CSVs (`refresh_duckdb.py --reload` from `original_data/`). The sync scripts
  only ever pulled small daily deltas, usually one page.

### What was built
`scripts/download_sharadar_bulk.py` works like this:
1. Request the export.
2. Wait for `fresh`, staying under Nasdaq's 60 export calls per hour.
3. Stream the signed S3 zip, whose link is valid for 30 minutes.
4. Extract the CSV.
5. Log to `logs/`.

The existing `refresh_duckdb.py --reload` then loads the CSVs.

| Table | Rows | History |
|---|---|---|
| sep_base (SEP) | 45,627,798 | 1997-12-31 → 2026-11-25, 21,050 tickers |
| daily | 40,061,847 | 1998-12-01 → 2026-11-25 |
| sf1 | 3,240,260 | 1990-06-06 → 2026-11-25, all 6 dimensions |
| sf2 | 11,625,418 | 2008 → 2026-11-25 |
| sf3 / sf3a / sf3b | 83,881,774 / 684,136 / 315,733 | 2013-06-30 → 2026-09-30 |
| sfp | 15,941,312 | 1997 → 2026-11-25 |
| events / actions | 2,550,702 / 723,668 | 1993 / 1997 → 2026 |
| tickers / sp500 / metrics / indicators | 74,717 / 60,191 / 31,185 / 426 | — |

The download took about 3 minutes and produced about 17 GB of CSV.

Load checks:
- Row counts matched the downloads exactly.
- Every date column came through as a real DATE.
- `sep_base` and `daily` have no duplicate (ticker, date) rows.

### Schema changes found in SHARADAR
- **`sf3`:** `calendardate` → `date`, and `investorname` → `investorid`.
- **`metrics`:** the export is now a **latest-only snapshot**, one row per ticker.
  The old database had built up daily snapshots through
  `refresh_duckdb.py --pull-metrics`.

### Shared base layer
`scripts/export_base_parquet.py` writes the 14 raw tables to
`~/projects/quant/data/base/*.parquet` (2.7 GB, about 12 s). Row counts are
verified, files are written atomically, and a manifest is kept. Research repos
read these files instead of `kairos.duckdb`, for three reasons:
- DuckDB allows only one process to write a database file at a time.
- Parquet can be read by any number of processes at once.
- Base data can't be modified by accident.

Raw zips are kept in `~/projects/quant/data/sharadar/zips/`.

## 3. Pipeline fixes

The old database already held tables from earlier runs, which hid several
missing steps. On a fresh database these failures appeared:

| Where | Problem | Fix |
|---|---|---|
| `run_pipeline.py` | Steps ran as bare `python`. Outside the venv that isn't on PATH, and the resulting `FileNotFoundError` was treated as "skip", so a run could report success having done nothing. | Use `sys.executable`. |
| `run_pipeline.py` Phase 4 | `build_composite_long_v2.py` reads `feat_composite_long` and `feat_value`, which no pipeline step built. | Added `build_composite_long.py` and `value_features.py` to Phase 4. |
| `institutional_factor_academic.py` | Used the old sf3 column names. | Uses `date` / `investorid`. |
| `value_features.py` | Used `metrics` as its daily price history, which is now one row per ticker. | Daily price comes from `sep_base_academic.closeunadj`, which matches the as-reported `tbvps`. |
| `rebuild_feat_fundamental.py` | Its old-versus-new comparison crashed when no previous table existed. The table itself was built fine. | Skip the comparison on a fresh database. |
| `build_feature_matrix_v2.py` | A summary print used `alpha_composite_v5`, which the pipeline no longer builds. | Removed from the print. |
| `validate_factor_ic.py` (both copies) | Read `sep`; the pipeline uses `sep_base`. | `FROM sep_base`. |

A static audit of the table each script reads against what earlier steps create
found no further gaps.

## 4. Model training on the GPU

- Both training scripts set `device` to `cuda` when XGBoost has CUDA support.
  Override with `KAIROS_XGB_DEVICE=cpu`.
- `shap.TreeExplainer` can't parse XGBoost 3 models ("could not convert string to
  float"). SHAP values now come from XGBoost's own `pred_contribs`, which runs on
  the GPU; `shap` is still used for the plots. Checked on a toy model: the
  contributions sum to the prediction and the importances rank correctly.
- **Build order on a fresh database:** Phases 1–5 → Phase 7 → train v2 → train
  v2_tuned → Phase 6 → Phase 7.
- Each training run, with 7-year walk-forward CV, final models and SHAP, takes
  about 2 minutes.

**Baseline** (walk-forward CV with test years 2019–2025, mean rank IC):

| Model | Classifier IC | Regressor IC |
|---|---|---|
| v2 | 0.0376 | 0.0058 |
| v2_tuned (production) | **0.0422** | 0.0061 |

These numbers are **optimistic**; see section 6.

Final state:
- `feat_matrix_v2` has 7,127,188 rows and 111 columns, through 2026-11-25.
- All 2,324 stocks in the universe on that date have `alpha_ml_v2_tuned_clf`.

## 5. Workspace restructure

```
~/projects/quant/
├── CLAUDE.md          workspace guide for Claude Code
├── data/              shared: base/*.parquet, sharadar/zips
├── docs/              shared reference (e.g. NVIDIA DGX Spark guide)
├── kairos-modeling/   this repo
└── quant-ranker/      new GPU-first ranker repo (Python 3.12, uv project, PyTorch 2.15 + XGBoost 3)
```

- Every path in this repo is relative, so moving the folder didn't break the code.
- The `.venv` had to be recreated, because venvs store absolute paths.
- `~/projects/kairos-modeling` is now a symlink to the new location.

GPU stack verified on the GB10 (sm_121):

| Stack | Result |
|---|---|
| PyTorch 2.15 (PyPI aarch64 wheel, CUDA 13.2) | float64 0.42 TFLOPS, float32 19.7, TF32 34.4, bf16 97 |
| GRU training | ~190k samples/s over 60-day × 100-feature windows |
| GPU memory | A 14 GB `[7000 × 5000 × 100]` float32 panel fits on the GPU |

The 47× gap between float64 and float32 is why new projects store data as
float32 and train in bf16.

## 6. Known issues (backtests are optimistic)

These were found during the rebuild. They're documented in
`../quant-ranker/PLAN.md` and are the reason for the new ranker project.

- **Survivorship bias:** `create_option_b_universe.py` picks tickers by
  *current* 60-day dollar volume and latest price, then uses their full history.
- **Restated fundamentals:** `build_composite_long.py` and `value_features.py`
  read SF1 `MRQ`, which includes later restatements. Point-in-time would be
  `ARQ`/`ART` + `datekey`.
- **Unlagged 13F:** `institutional_factor_academic.py` treats the quarter-end
  date as the date the holdings became public. Filings are actually due up to
  45 days later.
- **Mixed security types:** the same script sums SF3 `units` across shares,
  calls, puts and other security types.
- **Universe drop:** Phase 1 logs 6,972 tickers passing the volume and price
  filters, but only 2,325 make it into the universe. Not yet investigated.

## 7. Open items

- [ ] `quant-ranker`, Phase 0: point-in-time universe that includes delisted
      stocks, plus forward-return targets.
- [ ] `quant-ranker`, Phase 1: walk-forward harness, then score the legacy
      signal on it to get an honest baseline.
- [ ] Investigate the Phase 1 universe drop (6,972 → 2,325).
- [ ] Set up GitHub auth on this machine (`gh auth login` + `gh auth setup-git`,
      or an SSH key), so pushes don't prompt and `quant-ranker` can be published.
- [ ] Rotate the Nasdaq Data Link API key; it was exposed in an earlier
      session's logs and chat.
- [ ] Verify RAPIDS cuDF / Polars GPU on aarch64, if GPU dataframes are needed.

## Commits

| Commit | Summary |
|---|---|
| `025c1f7` | requirements.txt, bulk downloader, `sep_base` fix in the validation scripts |
| `656a89c` | Pipeline revival fixes, GPU training, SHAP / pyarrow, base-layer export |
| `32fa856` | Shared `QUANT_DATA_DIR` data paths; research scaffold moved to quant-ranker |
| `4055105` | CLAUDE.md rewritten for the GB10 workspace |
