# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Kairos Phase 4 is a quantitative trading system implementing a 7-phase ML pipeline for stock selection and weekly portfolio rebalancing. It uses the "Risk4" methodology combined with machine learning predictions to generate stock picks, executed via Alpaca API.

**Core workflow:** Download SHARADAR data -> Build features -> Generate alpha signals -> Detect market regime -> Produce weekly rebalance recommendations -> Execute trades.

**Current mode (since Nov 2026): research/training, not execution.** Do not generate rebalances or place Alpaca orders unless the user explicitly asks. New modelling work happens in the sibling repo `../quant-ranker`; this repo is the legacy pipeline and the baseline to beat.

## Where This Repo Lives

This repo is part of the `~/projects/quant/` workspace (see `../CLAUDE.md`):

```
~/projects/quant/
├── data/                    shared by all quant repos (not in git)
│   ├── base/*.parquet       read-only SHARADAR base layer, written by scripts/export_base_parquet.py
│   └── sharadar/zips/       raw Nasdaq bulk-export zips (backup)
├── kairos-modeling/         this repo
└── quant-ranker/            GPU-first stock ranker (XGBoost + PyTorch)
```

The shared data location is `$QUANT_DATA_DIR`, defaulting to `../data`. All paths inside this repo are relative to the repo root.

## Technology Stack

- **Machine:** NVIDIA GB10 Grace Blackwell (aarch64, CUDA 13 driver, ~128 GB unified memory), Ubuntu 24.04
- **Python 3.11** in `.venv`, managed by `uv` from `requirements.txt` (no conda on this machine; `conda_env.yaml` is the historical x86 setup)
- **Versions:** pinned to the majors the project was built on (numpy<2, pandas<3, DuckDB 1.x), except XGBoost 3.x, because only 3.x aarch64 wheels include CUDA
- **DuckDB:** working database `data/kairos.duckdb` (~27 GB: raw tables + all pipeline tables)
- **ML:** XGBoost on the GPU (`device="cuda"`, override with `KAIROS_XGB_DEVICE=cpu`), Optuna, SHAP (values computed via XGBoost `pred_contribs`)
- **Data source:** SHARADAR via the Nasdaq Data Link bulk exporter
- **Broker:** Alpaca API (paper and live trading)
- **Execution:** Manual CLI (automation via Docker/cron planned but not yet implemented)

## Common Commands

All commands run from the repo root. Either prefix with `.venv/bin/python` (as below) or `source .venv/bin/activate` first.

### Environment Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

A venv stores absolute paths: if the repo folder moves, delete `.venv` and recreate it.

### Check Data Freshness

```bash
.venv/bin/python -c "
import duckdb
con = duckdb.connect('data/kairos.duckdb', read_only=True)
print('sep_base:', con.execute('SELECT MAX(date) FROM sep_base').fetchone()[0])
print('feat_matrix_v2:', con.execute('SELECT MAX(date) FROM feat_matrix_v2').fetchone()[0])
print('regime_history:', con.execute('SELECT MAX(date) FROM regime_history_academic').fetchone()[0])
con.close()
"
```

### Data: full download (rebuild from scratch)

Needs `NASDAQ_DATA_LINK_API_KEY` in the environment. Cursor pagination returns HTTP 500 on SHARADAR (Nasdaq's big-data backend), so full history comes from the bulk exporter:

```bash
.venv/bin/python scripts/download_sharadar_bulk.py      # 14 tables -> original_data/*.csv (+ zips in ../data/sharadar/zips)
.venv/bin/python scripts/refresh_duckdb.py --db data/kairos.duckdb --reload --csv-dir original_data   # loads + deletes the CSVs
.venv/bin/python scripts/export_base_parquet.py         # writes the shared ../data/base/*.parquet
```

### Data: daily sync

Replaces each raw table with SHARADAR's current full export (about 3 minutes for all 14). Safe to re-run any time; a failed table is left unchanged. Reads the API key from the environment or `.env`, logs to `logs/`. Don't use the older `smart_data_sync.py`: it has the paging bug (cursors are single-use) and appends duplicate SF1 rows.

```bash
.venv/bin/python scripts/smart_data_sync_v2.py --db data/kairos.duckdb
.venv/bin/python scripts/export_base_parquet.py         # refresh the shared base layer afterwards
```

### Run Pipeline

```bash
.venv/bin/python scripts/run_pipeline.py --list                                              # show phases
.venv/bin/python scripts/run_pipeline.py --db data/kairos.duckdb --date YYYY-MM-DD          # all phases
.venv/bin/python scripts/run_pipeline.py --db data/kairos.duckdb --date YYYY-MM-DD --phase 5  # one phase
```

Use the last trading day in the data for `--date`. `run_pipeline.py` logs to the console only, so tee it into `logs/`:
`... 2>&1 | tee logs/pipeline_$(date +%Y%m%d_%H%M%S).log`. It continues past failed scripts, so run phase by phase and check for `✗ Failed`.

### Train the ML Models

Phase 6 needs trained models in `scripts/ml/outputs/` (gitignored). Training uses the GPU automatically.

```bash
.venv/bin/python scripts/ml/train_xgb_alpha_v2.py --db data/kairos.duckdb          # base model first
.venv/bin/python scripts/ml/train_xgb_alpha_v2_tuned.py --db data/kairos.duckdb    # tuned (production) model
```

**Order on a fresh database:** Phases 1–5 → Phase 7 → train v2 → train v2_tuned → Phase 6 → Phase 7 again. The training evaluation joins `feat_matrix_v2`, and Phase 7 picks up the ML columns from Phase 6.

### Weekly Rebalance Workflow (execution mode only)

See **`docs/WEEKLY_REBALANCE_QUICKREF.md`**. Do not run this unless the user explicitly switches back to execution.

```bash
# Step 1: Check rebalance schedule
.venv/bin/python scripts/production/check_rebalance.py --date YYYY-MM-DD

# Step 2: Generate picks (with prior holdings for turnover smoothing)
.venv/bin/python scripts/production/generate_rebalance.py \
    --db data/kairos.duckdb \
    --date YYYY-MM-DD \
    --portfolio-value XXXXX \
    --prior-holdings outputs/rebalance/PRIOR-DATE/picks.csv

# Step 3: Preview orders
.venv/bin/python scripts/production/execute_alpaca_rebalance.py \
    --picks outputs/rebalance/YYYY-MM-DD/picks.csv \
    --preview

# Step 4: Execute orders (type YES when prompted)
.venv/bin/python scripts/production/execute_alpaca_rebalance.py \
    --picks outputs/rebalance/YYYY-MM-DD/picks.csv \
    --execute
```

## Pipeline Architecture

The system processes data through 7 sequential phases defined in `scripts/run_pipeline.py`:

| Phase | Name | Key Scripts |
|-------|------|-------------|
| 1 | Universe & Base | `create_option_b_universe.py`, `create_academic_base.py` |
| 2 | Technical Features | `price_action_features.py`, `trend_features.py`, `statistical_features.py`, etc. |
| 3 | Fundamental Factors | `build_value_factors_v2.py`, `build_quality_factors_v2.py`, `build_momentum_factors_v2.py`, `build_insider_factors.py`, `institutional_factor_academic.py`, `rebuild_feat_fundamental.py` |
| 4 | Composites (Base) | `build_composite_long.py`, `value_features.py`, `build_composite_long_v2.py`, `build_academic_composite_factors.py`, `build_composite_v31.py`, `smooth_alpha_v31.py`, `build_composite_v32b.py` |
| 5 | Regime & Final Composites | `regime_detector_academic.py`, `build_composite_v33_regime.py`, `build_alpha_composite_v7.py`, `build_alpha_composite_v8.py` |
| 6 | ML Predictions | `generate_ml_predictions_v2.py`, `generate_ml_predictions_v2_tuned.py` |
| 7 | Feature Matrix Assembly | `build_feature_matrix_v2.py` |

## Key Database Tables

**Raw (SHARADAR, loaded by refresh_duckdb.py):**
- `sep_base` - Daily prices (SEP), all tickers incl. delisted
- `daily` - Daily fundamental ratios
- `sf1` - Quarterly/annual fundamentals (dimensions ARQ/ART/ARY = as reported, MRQ/MRT/MRY = restated)
- `sf2` - Insider transactions; `sf3`, `sf3a`, `sf3b` - Institutional holdings (sf3 columns: `date`, `investorid`)
- `tickers` - Ticker metadata including sector
- `metrics` - **Latest snapshot only** (one row per ticker); not a history
- `sfp`, `actions`, `events`, `sp500`, `indicators`

**Pipeline input:**
- `sep_base_academic` - Daily OHLCV for the Phase 1 universe

**Feature Tables:**
- `feat_technical_*` - Technical indicators
- `feat_value_v2`, `feat_quality_v2`, `feat_momentum_v2` - Factor composites
- `feat_composite_v33_regime` - Regime-aware alpha
- `alpha_ml_v2_tuned_clf` - ML-based alpha signal (default for rebalancing)
- `alpha_composite_v8` - Rule-based alpha signal (legacy)

**Output:**
- `feat_matrix_v2` - Final 100+ column feature set for rebalancing
- `regime_history_academic` - Bull/bear + volatility regime state

## Rebalancing System

Key parameters (from `scripts/production/generate_rebalance.py` ML_CONFIG):
- **TOP_N:** 75 stocks
- **REBALANCE_FREQ:** Last trading day of each week (weekly rebalance)
- **TARGET_VOL:** 25% annual
- **MIN_ADV:** $2M average daily volume
- **MAX_POSITION:** 3% per stock
- **MAX_SECTOR:** 2x universe weight
- **MAX_TURNOVER:** 30% per rebalance
- **ALPHA_COLUMN:** `alpha_ml_v2_tuned_clf` (ML-based predictions)

Output artifacts in `outputs/rebalance/{date}/`:
- `picks.csv` - Stock picks with target weights
- `trades.csv` - Buy/sell orders
- `portfolio_summary.json` - Summary metrics
- `schedule.json` - Upcoming rebalance dates
- `alpaca_orders_*.csv` - Order execution results

## Alpaca Configuration

Alpaca API credentials are hardcoded as defaults in `scripts/production/execute_alpaca_rebalance.py` (lines 61-62). No environment variables needed for paper trading.

**Paper Trading Notes:**
- Auto-uses intraday market orders (MOO simulation is unreliable)
- If market is closed, orders go to "accepted" status and execute at next open
- Use `--force-moo` only for testing MOO behavior

## Directory Structure

```
scripts/
├── run_pipeline.py              # Master orchestrator
├── download_sharadar_bulk.py    # Full SHARADAR download (bulk exporter)
├── refresh_duckdb.py            # Load downloaded CSVs into DuckDB (--reload)
├── export_base_parquet.py       # Raw tables -> shared ../data/base/*.parquet
├── smart_data_sync_v2.py        # Daily sync: full-table replace via the bulk exporter
├── features/                    # Feature engineering (30+ scripts)
├── ml/                          # ML model training and prediction
│   └── outputs/                 # Trained models, CV results, SHAP plots (gitignored)
├── regime/                      # Market regime detection
├── production/                  # Rebalancing and trade execution
├── backtesting/                 # Validation and performance testing
├── sep_dataset/feature_sets/    # option_b_universe.csv (Phase 1 output, gitignored)
└── backtest_validation_suite/

docker/                          # (Planned, not yet implemented)

data/
└── kairos.duckdb                # Working database (~27 GB, gitignored)

original_data/                   # Transient CSVs between download and reload (gitignored)
logs/                            # Run logs (gitignored)
outputs/
└── rebalance/                   # Weekly rebalance outputs

docs/
├── KAIROS_PIPELINE_GUIDE.md      # Comprehensive documentation
└── WEEKLY_REBALANCE_QUICKREF.md  # Quick reference for weekly runs
```

## Key Files to Understand First

1. `scripts/run_pipeline.py` - Core orchestration logic, defines all 7 phases
2. `scripts/production/generate_rebalance.py` - Risk4 rebalancing algorithm (see ML_CONFIG for current parameters)
3. `docs/WEEKLY_REBALANCE_QUICKREF.md` - **Quick reference for weekly rebalance runs**
4. `docs/KAIROS_PIPELINE_GUIDE.md` - Comprehensive consolidated documentation
5. `scripts/build_feature_matrix_v2.py` - Final feature assembly
6. `scripts/ml/generate_ml_predictions_v2_tuned.py` - ML alpha signal generation
7. `docs/GB10_REBUILD_2026-11.md` - **History of the Nov 2026 rebuild on the GB10**: what broke, fixes, decisions, baseline numbers, open items

## Conventions

- Every script or long-running job writes a timestamped log file to `logs/`.
- Use `.venv/bin/python` explicitly (or activate the venv); bare `python` may not exist on PATH.

## Known Issues

- **Backtest results are optimistic.** These point-in-time problems are documented in `../quant-ranker/PLAN.md`:
  - The Phase 1 universe is picked by *current* liquidity, so it has survivorship bias.
  - `build_composite_long.py` and `value_features.py` use restated SF1 `MRQ` data.
  - `institutional_factor_academic.py` doesn't lag 13F holdings (~45 days) and sums all SF3 security types.
- Baseline (walk-forward CV 2019–2025, Nov 2026 rebuild): `v2_tuned` classifier mean rank IC 0.042, v2 classifier 0.038 (both inflated by the issues above).
- `alpha_composite_v5`/`v6` are no longer built by the pipeline (only used by `validate_factor_ic.py`).
- Alpaca paper trading MOO (market-on-open) orders unreliable; system auto-uses intraday market orders as workaround
- "asset is not active" errors during order execution are normal for delisted stocks - safe to ignore
