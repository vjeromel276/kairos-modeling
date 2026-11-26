"""
Read-only access to the Kairos base data layer (data/base/*.parquet).

Every project reads base data through `connect()`. Base tables appear under the
`base` schema (e.g. `base.sep_base`, `base.sf1`) as views over Parquet files, so:
  - base data cannot be modified from a project (they are views over files that
    only scripts/export_base_parquet.py writes),
  - any number of projects can read concurrently (no DuckDB file lock),
  - project outputs go in the project's own DuckDB file (the `main` schema), and
    it is always obvious which tables are base vs. derived.

Example:
    from projects.common.base import connect
    con = connect("projects/stock_ranker/data/ranker.duckdb")
    con.execute("CREATE TABLE prices AS SELECT * FROM base.sep_base WHERE date >= '2010-01-01'")
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT / "data" / "base"


def available_tables(base_dir: Path = BASE_DIR) -> list[str]:
    return sorted(p.stem for p in base_dir.glob("*.parquet"))


def manifest(base_dir: Path = BASE_DIR) -> dict:
    path = base_dir / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def connect(db_path: str | Path | None = None, base_dir: Path = BASE_DIR,
            threads: int | None = None, memory_limit: str | None = None) -> duckdb.DuckDBPyConnection:
    """Open a project DuckDB (in-memory if db_path is None) with base tables mounted as `base.*`."""
    tables = available_tables(base_dir)
    if not tables:
        raise FileNotFoundError(
            f"No base tables in {base_dir}. Run: python scripts/export_base_parquet.py")

    if db_path is not None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path) if db_path is not None else ":memory:")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    if memory_limit:
        con.execute(f"SET memory_limit = '{memory_limit}'")

    # Views live in a separate in-memory catalog, so they are never persisted
    # into the project database file and never shadow project tables.
    con.execute("ATTACH ':memory:' AS base")
    for t in tables:
        path = (base_dir / f"{t}.parquet").as_posix()
        con.execute(f"CREATE VIEW base.{t} AS SELECT * FROM read_parquet('{path}')")
    return con
