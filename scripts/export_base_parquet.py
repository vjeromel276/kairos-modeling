#!/usr/bin/env python3
"""
scripts/export_base_parquet.py
==============================
Export the raw SHARADAR tables from data/kairos.duckdb into the read-only
base data layer shared by every repo in ~/projects/quant/:
$QUANT_DATA_DIR/base/<table>.parquet (+ manifest.json). QUANT_DATA_DIR
defaults to the "data" directory next to this repo (~/projects/quant/data).

Why: research repos (e.g. ../quant-ranker) must never modify base data, and DuckDB allows
only one process to hold a database file for writing. Parquet files can be
read by any number of processes at once, so every project (and the legacy
pipeline) can read the same base data concurrently without lock conflicts.

Only this script writes the base layer. Re-run it after a data sync.

Each file is written to <table>.parquet.tmp and renamed into place, so a
reader never sees a half-written file.

Usage:
    python scripts/export_base_parquet.py
    python scripts/export_base_parquet.py --tables sep_base daily
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
# Shared data for all repos in ~/projects/quant/ (sibling "data" dir), overridable.
QUANT_DATA_DIR = Path(os.environ.get("QUANT_DATA_DIR", PROJECT_ROOT.parent / "data"))

# Raw SHARADAR tables -> sort order (clusters rows so per-ticker/date reads skip data).
BASE_TABLES = {
    "sep_base": "ticker, date",
    "daily": "ticker, date",
    "sf1": "ticker, dimension, datekey",
    "sf2": "ticker, filingdate",
    "sf3": "ticker, calendardate",
    "sf3a": "ticker, calendardate",
    "sf3b": "investorname, calendardate",
    "sfp": "ticker, date",
    "tickers": "ticker",
    "metrics": "ticker",
    "actions": "ticker, date",
    "events": "ticker, date",
    "sp500": "date, ticker",
    "indicators": "\"table\", indicator",
}

logger = logging.getLogger("export_base_parquet")


def setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"export_base_parquet_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    logger.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return log_file


def order_by_clause(con: duckdb.DuckDBPyConnection, table: str, order: str) -> str:
    """Keep only sort columns that exist (sf3* date column naming varies)."""
    cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    wanted = [c.strip() for c in order.split(",")]
    present = []
    for c in wanted:
        name = c.strip('"')
        if name in cols:
            present.append(c)
        elif name == "calendardate" and "date" in cols:
            present.append("date")
    return f"ORDER BY {', '.join(present)}" if present else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(PROJECT_ROOT / "data" / "kairos.duckdb"))
    parser.add_argument("--out-dir", default=str(QUANT_DATA_DIR / "base"))
    parser.add_argument("--tables", nargs="+", choices=list(BASE_TABLES), default=list(BASE_TABLES))
    args = parser.parse_args()

    log_file = setup_logging()
    logger.info(f"Log file: {log_file.relative_to(PROJECT_ROOT)}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    con = duckdb.connect(args.db, read_only=True)
    existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    failed = []

    for table in args.tables:
        if table not in existing:
            logger.error(f"{table}: not in {args.db}")
            failed.append(table)
            continue
        t0 = time.time()
        final = out_dir / f"{table}.parquet"
        tmp = out_dir / f"{table}.parquet.tmp"
        order = order_by_clause(con, table, BASE_TABLES[table])
        con.execute(
            f"COPY (SELECT * FROM {table} {order}) TO '{tmp}' "
            f"(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 122880)"
        )
        src_rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        out_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{tmp}')").fetchone()[0]
        if src_rows != out_rows:
            tmp.unlink(missing_ok=True)
            logger.error(f"{table}: row mismatch (db {src_rows:,} vs parquet {out_rows:,}); not replaced")
            failed.append(table)
            continue
        tmp.replace(final)

        cols = {r[0]: r[1] for r in con.execute(f"DESCRIBE {table}").fetchall()}
        date_col = next((c for c in ("date", "datekey", "filingdate", "calendardate", "lastupdated")
                         if c in cols), None)
        max_date = (str(con.execute(f"SELECT MAX({date_col}) FROM {table}").fetchone()[0])
                    if date_col else None)
        manifest[table] = {
            "rows": out_rows,
            "columns": len(cols),
            "date_column": date_col,
            "max_date": max_date,
            "size_mb": round(final.stat().st_size / 1e6, 1),
            "exported_at": datetime.now().isoformat(timespec="seconds"),
        }
        logger.info(f"{table:11s} {out_rows:>12,} rows  {manifest[table]['size_mb']:>8,} MB  "
                    f"max {date_col}={max_date}  ({time.time() - t0:.0f}s)")

    con.close()
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info(f"Manifest: {manifest_path}")
    if failed:
        logger.error(f"Failed: {' '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
