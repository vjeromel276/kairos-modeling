# Stock Ranker

Goal: a cross-sectional stock ranking model that beats the legacy production
signal (`alpha_ml_v2_tuned_clf`) **on an honest, point-in-time evaluation** —
and to know by how much, net of costs.

Reads only the base data layer (`base.*`, see `projects/README.md`); writes only
to `projects/stock_ranker/data/ranker.duckdb`.

## Why a rebuild instead of tuning the legacy model

Issues found in the legacy pipeline that inflate its historical results:

| Issue | Where | Effect |
|---|---|---|
| Survivorship bias | `create_option_b_universe.py` picks tickers by **current** 60-day dollar volume and latest price, then uses their full history | Stocks that delisted or became illiquid vanish from the past; backtests look better than reality |
| Restated fundamentals | `build_composite_long.py` (quality/growth composites) reads SF1 `MRQ`, which includes later restatements | Look-ahead on historical dates; point-in-time is `ARQ`/`ART` + `datekey` |
| Unlagged 13F holdings | `institutional_factor_academic.py` uses the quarter-end date as the report date ("we don't have filingdate"); 13F filings are due up to 45 days later | Look-ahead of up to ~45 days in institutional factors |
| Mixed security types | Same script sums SF3 `units` across all `securitytype`s (shares, calls, puts, …) | Institutional "shares held" includes option contracts |

So the first deliverable is an evaluation harness the legacy signal and every
new model are scored on identically.

## Plan

### Phase 0 — Foundations
- [x] Base data layer: `scripts/export_base_parquet.py` → `data/base/*.parquet`
- [ ] Point-in-time universe, rebuilt every rebalance date:
      common stock (`tickers.category`), price ≥ $2, trailing 20-day median
      dollar volume ≥ $2M (matches production `MIN_ADV`), ≥ 252 days of history.
      **Includes stocks that later delisted.**
- [ ] Targets from `closeadj` (split/dividend adjusted): forward 5-day (weekly
      rebalance) and 20-day returns, excess vs. universe and vs. sector;
      cross-sectional rank versions. Delisted before horizon end → exit at last
      available price (documented approximation).

### Phase 1 — Evaluation harness
- Walk-forward: expanding train window, one test year per fold, **embargo =
  target horizon** between train and test (overlapping returns can't leak).
- Metrics per test period: rank IC (Spearman) mean / IR / % positive,
  top-minus-bottom decile spread, long-only top-75 portfolio (production
  constraints) with turnover and transaction costs, max drawdown.
- One report format for every signal, so results are directly comparable.

### Phase 2 — Baselines (the numbers to beat)
1. Simple factors: 12-1 momentum, short-term reversal, low volatility.
2. Legacy `alpha_ml_v2_tuned_clf`, scored on the same harness and dates.
3. Linear model (ridge) on the Phase 3 features.

### Phase 3 — Features (all point-in-time)
- Price/volume: momentum at several horizons, reversal, volatility, beta,
  liquidity, distance from highs.
- Valuation: `base.daily` ratios (verify how SHARADAR computes them).
- Fundamentals: SF1 `ARQ`/`ART` only, available from `datekey`; growth,
  profitability, accruals, leverage.
- Insider (SF2 by `filingdate`) and institutional (SF3, lagged ≥ 45 days).
- Cross-sectional normalisation per date (rank or z-score), sector-relative
  variants.

### Data representation (GB10)
- Feature panel stored as **float32** (half the memory of float64; XGBoost
  converts to float32 internally anyway, so no accuracy cost). Keeps more history
  and features resident in the GB10's unified memory.
- Precision is not the generalization lever; these are, and each is a tuned and
  walk-forward-compared setting rather than an assumption:
  - `max_bin` (histogram resolution): try 256 / 128 / 64 / 32 — coarser bins
    = coarser splits = stronger regularization (and faster GPU training).
  - Cross-sectional **rank / percentile transform** per date vs. z-score vs. raw.
  - Tree regularization: `min_child_weight`, depth, subsampling.

### Phase 4 — Models
- XGBoost learning-to-rank (`rank:pairwise` / `rank:ndcg`) grouped by date, and
  regression on rank targets; GPU training on the GB10.
- Optuna search *inside* the walk-forward (never tuned on test years).
- Ensembles across horizons / seeds; feature-importance stability checks.

### Phase 4b — Neural network track (PyTorch, GPU)
Same targets, same walk-forward harness, competing with the XGBoost models.
- **Data on the GPU:** the whole feature panel as one float32 tensor
  `[dates × stocks × features]` (~7k × ~5k × ~100 × 4 B ≈ 14 GB) resident in
  the GB10's unified memory; training windows are sliced by index on the fly,
  never materialised (materialised 60-day windows would be ~100× larger).
- **Temporal encoder (per stock):** last *L* days of that stock's features →
  embedding. Candidates: 1D-CNN/TCN, GRU/LSTM, small Transformer.
- **Cross-sectional layer (per date):** attention across all stocks on the same
  day, so each stock is scored relative to peers/sector, not in isolation.
- **Ranking loss:** optimise the within-day ordering (ListNet / pairwise /
  correlation-based), since the portfolio only uses the ranking.
- **Precision:** store float32; train with bf16 mixed precision (Blackwell
  tensor cores). float64 is not used for training (see "Data representation").
- **Non-stationarity:** cross-sectional normalisation per date; strong
  regularisation (dropout, weight decay, early stopping on the validation fold),
  ensembles over seeds.
- Prerequisite: verify a PyTorch CUDA build for aarch64 + sm_121 (the GB10 is
  the same chip as NVIDIA's DGX Spark, which has official setup guides).

### Phase 5 — Portfolio & comparison
- Plug the best signal into the production constraints (top 75, 3% max,
  sector caps, 30% turnover cap) and compare to legacy over the same period,
  net of costs. Promote only if it wins out-of-sample.

## Layout
```
projects/stock_ranker/
  README.md          this plan
  data/              ranker.duckdb (gitignored)
  universe.py        point-in-time universe
  targets.py         forward returns
  features/          feature families
  evaluate.py        walk-forward harness + report
  models/            model training
```

## Running
From the repo root, with the venv:
```bash
.venv/bin/python -m projects.stock_ranker.<module>
```
Every step logs to `logs/stock_ranker_*.log`.
