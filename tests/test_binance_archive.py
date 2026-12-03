from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import pandas as pd

from tcc2.binance_archive import load_binance_5m_archives, monthly_archive_urls


def _write_archive(path: Path, rows: list[list[object]]) -> None:
    csv_path = path.with_suffix('.csv')
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        csv.writer(handle).writerows(rows)
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, arcname=csv_path.name)
    csv_path.unlink()


def test_monthly_archive_urls_cover_warmup_through_frozen_end():
    urls = monthly_archive_urls('2020-01-01', '2026-09-30')
    assert len(urls) == 83
    assert urls[0].endswith('/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2019-11.zip')
    assert urls[-1].endswith('/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2026-09.zip')


def test_load_binance_5m_archives_parses_sorts_deduplicates_and_handles_timestamp_units(tmp_path: Path):
    archive = tmp_path / 'sample.zip'
    # First row uses microseconds (Binance spot archives from 2025 onward),
    # second/duplicate rows use milliseconds. Loader must normalize both to UTC.
    rows = [
        [1704067500000000, '101', '112', '99', '108', '12', 1704067799999999, '0', 10, '0', '0', '0'],
        [1704067200000, '100', '110', '95', '105', '11', 1704067499999, '0', 9, '0', '0', '0'],
        [1704067200000, '100', '110', '95', '105', '11', 1704067499999, '0', 9, '0', '0', '0'],
    ]
    _write_archive(archive, rows)

    df = load_binance_5m_archives([archive])

    assert list(df.columns) == ['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time']
    assert len(df) == 2
    assert str(df['open_time'].dt.tz) == 'UTC'
    assert df['open_time'].is_monotonic_increasing
    assert df['open_time'].is_unique
    assert df.loc[0, 'open_time'] == pd.Timestamp('2024-01-01T00:00:00Z')
    assert df.loc[1, 'open_time'] == pd.Timestamp('2024-01-01T00:05:00Z')
    assert df.loc[1, 'close'] == 108.0
