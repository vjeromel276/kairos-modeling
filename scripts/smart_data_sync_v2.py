#!/usr/bin/env python3
"""
scripts/smart_data_sync_v2.py
=============================
Daily SHARADAR sync: make the raw tables in DuckDB match SHARADAR exactly.

    .venv/bin/python scripts/smart_data_sync_v2.py --db data/kairos.duckdb

Safe to run any time, as often as you like. All 14 tables take a few minutes.

For each table:
1. Get the full table from Nasdaq's exporter (one zipped CSV).
2. Load it next to the current table, using the current table's column types.
3. Check it: same columns, not smaller than before, not older, no duplicate keys.
4. Swap it in, in one transaction. If anything fails, the old table stays as it was.

Why full replacement instead of "download only what's new" (Dec 2026 rewrite):
- The old version paged with Nasdaq's cursor_id and used each one twice (CSV for
  the data, JSON for the next cursor). Cursors are now SINGLE-USE, so any pull over
  20,000 rows died with HTTP 500, i.e. SEP after 4+ missed trading days.
- It appended revised rows next to the old ones (7,967 duplicates in SF1).
- It fetched only new dates. But a split or dividend rewrites a ticker's whole
  adjusted price history, so old rows ended up on a different scale than new ones,
  which looks like a huge fake return.
- SHARADAR also deletes rows (renamed tickers), corrects old SF2 filings without
  marking them, and publishes the newest day bit by bit through the evening.
  An incremental sync was tried: it was fast, but left thousands of stale rows
  after one week. A full copy has none of these problems and is quick here.

Usage:
    ... --check-only              # is there newer data? (no download, no writes)
    ... --tables SEP DAILY SF1    # some tables

Keep tables in step with each other: prefer syncing all of them.

API key: NASDAQ_DATA_LINK_API_KEY from the environment, else from the repo's .env.
Log: logs/smart_data_sync_v2_<timestamp>.log
"""

import argparse
import csv
import logging
import os
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

import duckdb
import requests

from download_sharadar_bulk import (API_KEY_ENV, BASE_URL, LOG_DIR, PROJECT_ROOT, TABLES,
                                    extract_csv, stream_download, wait_for_fresh)

# Column that shows how recent a table is (INDICATORS has none).
DATE_COLUMN = {"SF1": "lastupdated", "SF2": "filingdate", "TICKERS": "lastupdated", "INDICATORS": None}
DEFAULT_DATE_COLUMN = "date"

# Columns that identify a row, where the table has such a key. Checked for duplicates.
KEYS = {
    "SEP": ["ticker", "date"], "DAILY": ["ticker", "date"], "SFP": ["ticker", "date"],
    "SF1": ["ticker", "dimension", "datekey", "reportperiod"],
    "SF3A": ["ticker", "date"], "SF3B": ["investorid", "date"], "METRICS": ["ticker"],
}

POLL_SECONDS = 30
MIN_ROWS_RATIO = 0.99      # refuse a new table more than 1% smaller than the old one
PARTIAL_DAY_RATIO = 0.98   # newest day below this share of the previous day = still being published

logger = logging.getLogger("smart_data_sync_v2")


def setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"smart_data_sync_v2_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)])
    return log_file


def get_api_key() -> str:
    """Key from the environment, else from a NAME=value line in the repo's .env."""
    key = os.getenv(API_KEY_ENV)
    env_file = PROJECT_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == API_KEY_ENV:
                key = value.strip().strip("'\"")
    if not key:
        logger.error(f"{API_KEY_ENV} is not set and not in {env_file}")
        sys.exit(1)
    return key


def stats(conn: duckdb.DuckDBPyConnection, db_table: str, date_col: str | None) -> tuple:
    """(row count, newest date or None)"""
    newest = f"MAX({date_col})" if date_col else "NULL"
    return conn.execute(f"SELECT COUNT(*), {newest} FROM {db_table}").fetchone()


def check_table(session: requests.Session, table: str, date_col: str | None, newest, api_key: str) -> str:
    """--check-only: does SHARADAR have rows newer than ours?"""
    if not date_col:
        return "no date column to compare"
    resp = session.get(f"{BASE_URL}/{table}.json", timeout=60, headers={"X-Api-Token": api_key},
                       params={f"{date_col}.gt": str(newest), "qopts.columns": date_col, "qopts.per_page": 1})
    resp.raise_for_status()
    return "newer data available" if resp.json()["datatable"]["data"] else f"nothing newer than {newest}"


def download(session: requests.Session, table: str, api_key: str, tmp: Path) -> tuple[Path, int]:
    """Download the full table. Returns (csv path, number of CSV data lines)."""
    f = wait_for_fresh(session, table, api_key, poll_seconds=POLL_SECONDS)["file"]
    if (f.get("status") or "").lower() != "fresh":
        raise RuntimeError(f"export still '{f.get('status')}' (snapshot {f.get('data_snapshot_time')}); try later")
    zip_path, csv_path = tmp / f"{table}.zip", tmp / f"{table}.csv"
    size = stream_download(session, f["link"], zip_path)
    lines = extract_csv(zip_path, csv_path)
    zip_path.unlink()
    logger.info(f"  Downloaded {lines:,} rows ({size / 1e6:,.1f} MB, snapshot {f.get('data_snapshot_time')})")
    return csv_path, lines


def load_new(conn: duckdb.DuckDBPyConnection, db_table: str, csv_path: Path) -> str:
    """Load the CSV into <db_table>__new with the current table's column types."""
    types = {name: typ for name, typ, *_ in conn.execute(f"DESCRIBE {db_table}").fetchall()}
    with open(csv_path, newline="") as fh:
        header = next(csv.reader(fh))
    if set(header) != set(types):
        raise RuntimeError(f"SHARADAR changed the columns: added {set(header) - set(types)}, "
                           f"removed {set(types) - set(header)}. Update the table with a bulk reload.")
    columns = ", ".join(f"'{c}': '{types[c]}'" for c in header)
    select = ", ".join(f'"{c}"' for c in types)   # keep our column order
    new = f"{db_table}__new"
    conn.execute(f"""CREATE TABLE {new} AS SELECT {select}
                     FROM read_csv('{csv_path}', header=true, columns={{{columns}}})""")
    return new


def check_new(conn: duckdb.DuckDBPyConnection, table: str, new: str, date_col: str | None,
              old: tuple, lines: int) -> None:
    """Raise if the downloaded table looks wrong."""
    rows, newest = stats(conn, new, date_col)
    # `lines` counts newlines, so line breaks inside quoted text can only make it larger
    if rows > lines or rows < MIN_ROWS_RATIO * lines:
        raise RuntimeError(f"loaded {rows:,} rows from a CSV with {lines:,} lines")
    if rows < MIN_ROWS_RATIO * old[0]:
        raise RuntimeError(f"new table has {rows:,} rows, the current one {old[0]:,}")
    # min(today): ACTIONS lists future events, which can be cancelled
    if date_col and newest < min(old[1], date.today()):
        raise RuntimeError(f"new table ends {newest}, the current one {old[1]}")
    if table in KEYS:
        key = ", ".join(KEYS[table])
        dups = conn.execute(f"SELECT COUNT(*) FROM (SELECT 1 FROM {new} GROUP BY {key} HAVING COUNT(*) > 1)")
        if n := dups.fetchone()[0]:
            raise RuntimeError(f"{n:,} duplicate keys ({key}) in the download")


def report_days(conn: duckdb.DuckDBPyConnection, db_table: str) -> None:
    days = conn.execute(f"SELECT date, COUNT(*) FROM {db_table} GROUP BY 1 ORDER BY 1 DESC LIMIT 6").fetchall()
    logger.info("  Rows per day: " + ", ".join(f"{d:%m-%d}: {n:,}" for d, n in reversed(days)))
    if len(days) > 1 and days[0][1] < PARTIAL_DAY_RATIO * days[1][1]:
        logger.warning(f"  {days[0][0]} looks incomplete: SHARADAR is probably still publishing it. "
                       "The next run fills it in.")


def sync_table(conn: duckdb.DuckDBPyConnection, session: requests.Session, table: str, api_key: str,
               check_only: bool) -> str:
    db_table = TABLES[table]
    date_col = DATE_COLUMN.get(table, DEFAULT_DATE_COLUMN)
    old = stats(conn, db_table, date_col)
    logger.info(f"{table} -> {db_table} ({old[0]:,} rows, newest {old[1]})")
    if check_only:
        return check_table(session, table, date_col, old[1], api_key)

    with tempfile.TemporaryDirectory(prefix="sharadar_sync_") as tmp:
        csv_path, lines = download(session, table, api_key, Path(tmp))
        conn.execute("BEGIN")
        try:
            new = load_new(conn, db_table, csv_path)
            check_new(conn, table, new, date_col, old, lines)
            conn.execute(f"DROP TABLE {db_table}")
            conn.execute(f"ALTER TABLE {new} RENAME TO {db_table}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    now = stats(conn, db_table, date_col)
    if table in ("SEP", "DAILY", "SFP"):
        report_days(conn, db_table)
    return f"ok  {now[0]:>12,} rows ({now[0] - old[0]:+,}), newest {now[1]}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", required=True, help="Path to DuckDB database")
    parser.add_argument("--tables", nargs="+", choices=list(TABLES), default=list(TABLES))
    parser.add_argument("--check-only", action="store_true", help="report only; no download, no writes")
    args = parser.parse_args()

    log_file = setup_logging()
    logger.info(f"Log file: {log_file}")
    api_key = get_api_key()
    if not Path(args.db).exists():
        logger.error(f"{args.db} does not exist")
        return 1

    results = {}
    with duckdb.connect(args.db, read_only=args.check_only) as conn, requests.Session() as session:
        for table in args.tables:
            try:
                results[table] = sync_table(conn, session, table, api_key, args.check_only)
            except Exception as e:  # keep going with the other tables; report at the end
                logger.exception(f"{table}: FAILED, table left unchanged")
                results[table] = f"FAILED: {e}"

    logger.info("=" * 70)
    for table, status in results.items():
        logger.info(f"{table:10s} {status}")
    failed = [t for t, s in results.items() if s.startswith("FAILED")]
    if failed:
        logger.error(f"Failed: {' '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
