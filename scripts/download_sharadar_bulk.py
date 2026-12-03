#!/usr/bin/env python3
"""
scripts/download_sharadar_bulk.py
=================================
Full-history download of SHARADAR tables using the Nasdaq Data Link bulk
exporter (qopts.export=true), for building data/kairos.duckdb from scratch.

Why the exporter: SHARADAR is served from Nasdaq's "big data backend". Cursor
pagination (qopts.cursor_id) against it returns HTTP 500 after a page or two,
and Nasdaq's Tables API docs say to use the exporter for these datasets
regardless of size. This script is for the initial full load; for daily updates
use smart_data_sync_v2.py, which reuses the functions here.

Flow per table:
  1. GET /datatables/SHARADAR/{TABLE}.json?qopts.export=true
  2. Wait (re-requesting) until file.status == "fresh"
  3. Stream the zip from the signed link to $QUANT_DATA_DIR/sharadar/zips/{db_table}.zip
     (shared raw backup; QUANT_DATA_DIR defaults to ~/projects/quant/data)
  4. Extract the CSV to original_data/{db_table}.csv (transient, this repo)

Then load into DuckDB with the existing loader:
  python scripts/refresh_duckdb.py --db data/kairos.duckdb --reload --csv-dir original_data
(That loader names each table after the CSV file and deletes the CSV after
loading; the zips stay in $QUANT_DATA_DIR/sharadar/zips/ as the raw backup.)

Limits (Nasdaq): exporter calls are capped at 60/hour; the signed link is
valid for 30 minutes. Both are handled here.

Usage:
    python scripts/download_sharadar_bulk.py                     # all tables
    python scripts/download_sharadar_bulk.py --tables SEP SF1    # some tables
    python scripts/download_sharadar_bulk.py --force             # re-download existing zips

Environment:
    NASDAQ_DATA_LINK_API_KEY
"""

import argparse
import json
import logging
import os
import sys
import time
import zipfile
from collections import deque
from datetime import datetime
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
# Shared data for all repos in ~/projects/quant/ (sibling "data" dir), overridable.
QUANT_DATA_DIR = Path(os.environ.get("QUANT_DATA_DIR", PROJECT_ROOT.parent / "data"))
API_KEY_ENV = "NASDAQ_DATA_LINK_API_KEY"
BASE_URL = "https://data.nasdaq.com/api/v3/datatables/SHARADAR"

# API table -> DuckDB table name used by the pipeline (CSV is named after this).
TABLES = {
    "SEP": "sep_base",       # pipeline reads sep_base (13 scripts)
    "DAILY": "daily",
    "SF1": "sf1",
    "SF2": "sf2",
    "TICKERS": "tickers",
    "METRICS": "metrics",
    "ACTIONS": "actions",
    "EVENTS": "events",
    "SP500": "sp500",
    "INDICATORS": "indicators",
    "SFP": "sfp",
    "SF3A": "sf3a",
    "SF3B": "sf3b",
    "SF3": "sf3",            # largest table, last
}

MAX_EXPORT_CALLS_PER_HOUR = 55   # Nasdaq limit is 60; keep a margin
POLL_SECONDS = 120               # wait between status checks while a file is being built
MAX_WAIT_SECONDS = 60 * 60       # per table, before giving up on "fresh"
CHUNK = 8 * 1024 * 1024

logger = logging.getLogger("download_sharadar_bulk")
_export_calls: deque = deque()


def setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"download_sharadar_bulk_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    logger.setLevel(logging.DEBUG)
    for handler, level in ((logging.StreamHandler(sys.stdout), logging.INFO),
                           (logging.FileHandler(log_file), logging.DEBUG)):
        handler.setLevel(level)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return log_file


def _respect_export_rate_limit() -> None:
    """Block until another exporter call fits under MAX_EXPORT_CALLS_PER_HOUR."""
    while True:
        now = time.time()
        while _export_calls and now - _export_calls[0] > 3600:
            _export_calls.popleft()
        if len(_export_calls) < MAX_EXPORT_CALLS_PER_HOUR:
            _export_calls.append(now)
            return
        wait = int(3600 - (now - _export_calls[0])) + 5
        logger.info(f"  Exporter rate limit reached; sleeping {wait}s")
        time.sleep(wait)


def request_export(session: requests.Session, table: str, api_key: str) -> dict:
    """One exporter call. Returns the datatable_bulk_download dict.

    The key goes in a header, not the URL, so it can't leak through error messages.
    """
    for attempt in range(1, 6):
        _respect_export_rate_limit()
        try:
            resp = session.get(
                f"{BASE_URL}/{table}.json",
                params={"qopts.export": "true"},
                headers={"X-Api-Token": api_key},
                timeout=120,
            )
        except requests.RequestException as e:
            logger.warning(f"  {table}: export request error (attempt {attempt}/5): {e}")
            time.sleep(30 * attempt)
            continue
        if resp.status_code == 200:
            return resp.json()["datatable_bulk_download"]
        logger.warning(f"  {table}: export HTTP {resp.status_code} (attempt {attempt}/5): {resp.text[:200]}")
        time.sleep(60 * attempt)
    raise RuntimeError(f"{table}: exporter request failed after 5 attempts")


def wait_for_fresh(session: requests.Session, table: str, api_key: str,
                   poll_seconds: int = POLL_SECONDS) -> dict:
    """Re-request the export until status is 'fresh'. Returns the final payload."""
    started = time.time()
    while True:
        payload = request_export(session, table, api_key)
        f = payload["file"]
        status = (f.get("status") or "").lower()
        logger.debug(f"  {table}: status={status} snapshot={f.get('data_snapshot_time')}")
        if status == "fresh" and f.get("link"):
            return payload
        waited = time.time() - started
        if waited >= MAX_WAIT_SECONDS:
            if status == "regenerating" and f.get("link"):
                logger.warning(f"  {table}: still regenerating after {int(waited)}s; "
                               f"using previous snapshot {f.get('data_snapshot_time')}")
                return payload
            raise RuntimeError(f"{table}: export not ready after {int(waited)}s (status={status})")
        logger.info(f"  {table}: status '{status}', checking again in {poll_seconds}s "
                    f"({int(waited)}s waited)")
        time.sleep(poll_seconds)


def stream_download(session: requests.Session, url: str, dest: Path) -> int:
    """Stream url to dest via a .part file. Returns bytes written."""
    part = dest.with_suffix(dest.suffix + ".part")
    written = 0
    last_report = time.time()
    with session.get(url, stream=True, timeout=(30, 600)) as resp:
        resp.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in resp.iter_content(CHUNK):
                fh.write(chunk)
                written += len(chunk)
                if time.time() - last_report > 30:
                    logger.info(f"    ... {written / 1e6:,.0f} MB")
                    last_report = time.time()
    part.replace(dest)
    return written


def extract_csv(zip_path: Path, csv_path: Path) -> int:
    """Extract the single CSV in zip_path to csv_path. Returns data rows (excl. header)."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if len(members) != 1:
            raise RuntimeError(f"{zip_path.name}: expected 1 CSV, found {members}")
        part = csv_path.with_suffix(".csv.part")
        newlines = 0
        last_byte = b""
        with zf.open(members[0]) as src, open(part, "wb") as dst:
            while chunk := src.read(CHUNK):
                dst.write(chunk)
                newlines += chunk.count(b"\n")
                last_byte = chunk[-1:]
    part.replace(csv_path)
    lines = newlines + (1 if last_byte and last_byte != b"\n" else 0)
    return max(lines - 1, 0)


def download_table(session: requests.Session, table: str, db_table: str, api_key: str,
                   out_dir: Path, zips_dir: Path, force: bool) -> dict:
    zip_path = zips_dir / f"{db_table}.zip"
    csv_path = out_dir / f"{db_table}.csv"
    result = {"table": table, "db_table": db_table, "status": "failed"}

    if zip_path.exists() and not force:
        logger.info(f"{table}: zip already present, re-extracting (use --force to re-download)")
    else:
        logger.info(f"{table}: requesting export")
        payload = wait_for_fresh(session, table, api_key)
        f = payload["file"]
        result["snapshot"] = f.get("data_snapshot_time")
        result["last_refreshed"] = payload.get("datatable", {}).get("last_refreshed_time")
        logger.info(f"{table}: export ready (snapshot {result['snapshot']}), downloading zip")

        for attempt in range(1, 4):
            try:
                size = stream_download(session, f["link"], zip_path)
                break
            except requests.RequestException as e:
                logger.warning(f"{table}: zip download failed (attempt {attempt}/3): {e}")
                if attempt == 3:
                    raise
                # signed link may have expired (30 min); ask for a new one
                f = wait_for_fresh(session, table, api_key)["file"]
        logger.info(f"{table}: zip {size / 1e6:,.1f} MB -> {zip_path}")

    rows = extract_csv(zip_path, csv_path)
    result.update(status="ok", rows=rows, zip_mb=round(zip_path.stat().st_size / 1e6, 1),
                  csv_mb=round(csv_path.stat().st_size / 1e6, 1))
    logger.info(f"{table}: {rows:,} rows -> {csv_path.relative_to(PROJECT_ROOT)} "
                f"({result['csv_mb']:,} MB)")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", nargs="+", choices=list(TABLES), default=list(TABLES))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "original_data"))
    parser.add_argument("--force", action="store_true", help="re-download zips that already exist")
    parser.add_argument("--zips-dir", default=str(QUANT_DATA_DIR / "sharadar" / "zips"),
                        help="where raw export zips are kept (shared across quant repos)")
    args = parser.parse_args()

    log_file = setup_logging()
    logger.info(f"Log file: {log_file.relative_to(PROJECT_ROOT)}")

    api_key = os.getenv(API_KEY_ENV)
    if not api_key:
        logger.error(f"{API_KEY_ENV} is not set")
        return 1

    out_dir = Path(args.out_dir)
    zips_dir = Path(args.zips_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zips_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with requests.Session() as session:
        for table in args.tables:
            t0 = time.time()
            try:
                res = download_table(session, table, TABLES[table], api_key, out_dir, zips_dir, args.force)
            except Exception as e:  # keep going; report at the end
                logger.error(f"{table}: FAILED - {e}")
                res = {"table": table, "db_table": TABLES[table], "status": "failed", "error": str(e)}
            res["seconds"] = round(time.time() - t0)
            results.append(res)

    manifest = zips_dir.parent / f"manifest_{datetime.now():%Y%m%d_%H%M%S}.json"
    manifest.write_text(json.dumps(results, indent=2))

    logger.info("")
    logger.info(f"{'TABLE':12s} {'DB TABLE':12s} {'STATUS':7s} {'ROWS':>14s} {'CSV MB':>10s}")
    for r in results:
        logger.info(f"{r['table']:12s} {r['db_table']:12s} {r['status']:7s} "
                    f"{r.get('rows', 0):>14,} {r.get('csv_mb', 0):>10,}")
    failed = [r["table"] for r in results if r["status"] != "ok"]
    logger.info(f"Manifest: {manifest}")
    if failed:
        logger.error(f"Failed tables: {' '.join(failed)}")
        return 1
    logger.info("All tables downloaded. Next: python scripts/refresh_duckdb.py "
                "--db data/kairos.duckdb --reload --csv-dir original_data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
