# Projects

Research projects built on the Kairos base data, independent of the legacy
pipeline in `scripts/`.

## Rules

1. **Base data is read-only.** Projects read raw SHARADAR data only from the
   base layer `data/base/*.parquet`, through `projects.common.base.connect()`,
   which exposes it as `base.<table>` (e.g. `base.sep_base`, `base.sf1`).
   Only `scripts/export_base_parquet.py` writes `data/base/`.
2. **Each project owns its outputs.** Derived tables go in the project's own
   DuckDB file (e.g. `projects/stock_ranker/data/ranker.duckdb`), never in
   `data/kairos.duckdb`.
3. **Everything logs to a file** via `projects.common.logs.setup_logging(name)`
   → `logs/<name>_YYYYMMDD_HHMMSS.log`.
4. **Point-in-time only.** A feature for date *t* may use only data that was
   publicly available on *t* (filing dates, not period-end dates).

## Compute: GPU-first on the GB10

Projects target the Acer Veriton GN100 (NVIDIA GB10 Grace Blackwell: ARM CPU +
Blackwell GPU, compute capability 12.1, ~128 GB unified CPU/GPU memory).

| Stack | Status on GB10 |
|---|---|
| XGBoost 3.2 (PyPI aarch64 wheel, CUDA 12.9) | ✅ verified: `device="cuda"`, ~3.4× faster than CPU on a 1M×100 test |
| PyTorch 2.15 (`--index-url https://download.pytorch.org/whl/cu130`, CUDA 13.2 build) | ✅ verified 2026-11-26: sm_121 runs sm_120 kernels; 131 GB visible; matmul fp64 0.42 / fp32 19.7 / TF32 34.4 / **bf16 96 TFLOPS**; GRU over 60×100 windows trains at ~190k samples/s (bf16); a 14 GB `[7000×5000×100]` float32 panel fits on the GPU |
| RAPIDS cuDF / cuML (aarch64) | ☐ to verify — GPU dataframes for feature engineering |
| Polars GPU engine | ☐ to verify — runs on cuDF |

Design implications:
- Unified memory means datasets that OOM'd a 64 GB laptop fit in GPU-addressable
  memory; prefer loading a whole feature panel once and iterating models on it.
- Hyperparameter search (Optuna) should run many GPU trials, not a few CPU ones.
- Keep a CPU fallback (`device` chosen at runtime) so code still runs elsewhere.

## Refreshing base data
```bash
python scripts/download_sharadar_bulk.py        # full re-download (or smart_data_sync.py for deltas)
python scripts/refresh_duckdb.py --db data/kairos.duckdb --reload --csv-dir original_data
python scripts/export_base_parquet.py           # rebuild data/base/*.parquet
```

## Projects
| Project | Status | Goal |
|---|---|---|
| [stock_ranker](stock_ranker/README.md) | planning | Point-in-time cross-sectional stock ranker that beats the legacy signal |
