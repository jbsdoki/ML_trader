"""Bars repo: composite primary key dedupes duplicate upserts; Alpaca-only source."""

from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from storage.bars_repo import upsert_bars


def test_bars_second_upsert_same_pk_inserts_zero(
    sqlite_conn: sqlite3.Connection,
    sample_bars_df: pd.DataFrame,
) -> None:
    n1 = upsert_bars(sqlite_conn, sample_bars_df, "alpaca", "1d")
    assert n1 == 1
    n2 = upsert_bars(sqlite_conn, sample_bars_df, "alpaca", "1d")
    assert n2 == 0
    cnt = sqlite_conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    assert cnt == 1


def test_bars_reject_non_alpaca_source(
    sqlite_conn: sqlite3.Connection,
    sample_bars_df: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Alpaca-only"):
        upsert_bars(sqlite_conn, sample_bars_df, "other_vendor", "1d")
    cnt = sqlite_conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    assert cnt == 0
