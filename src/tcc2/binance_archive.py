from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from .integrity import verify_sha256

BASE_URL = "https://data.binance.vision/data"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trade_count", "taker_buy_base",
    "taker_buy_quote", "ignore",
]
OUTPUT_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


def monthly_archive_urls(
    start_date: str,
    end_date: str,
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    warmup_start: str = "2019-11-01",
) -> list[str]:
    start = min(pd.Timestamp(start_date), pd.Timestamp(warmup_start))
    end = pd.Timestamp(end_date)
    if end < start:
        raise ValueError("end_date must not precede start_date/warmup_start")
    months = pd.period_range(start=start, end=end, freq="M")
    return [
        f"{BASE_URL}/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month.strftime('%Y-%m')}.zip"
        for month in months
    ]


def download_archive(
    url: str,
    destination: Path,
    session: requests.Session | None = None,
) -> Path:
    client = session or requests.Session()
    response = client.get(url, timeout=60)
    response.raise_for_status()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(response.content)
    return destination


def _parse_checksum_text(text: str) -> str:
    tokens = text.strip().split()
    if not tokens or len(tokens[0]) != 64:
        raise ValueError("Invalid Binance checksum payload")
    return tokens[0].lower()


def download_binance_5m_archives(
    start_date: str,
    end_date: str,
    cache_dir: Path,
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    warmup_start: str = "2019-11-01",
) -> list[Path]:
    client = requests.Session()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for url in monthly_archive_urls(start_date, end_date, symbol, interval, warmup_start):
        name = Path(urlparse(url).path).name
        destination = cache / name
        checksum_response = client.get(url + ".CHECKSUM", timeout=60)
        checksum_response.raise_for_status()
        expected = _parse_checksum_text(checksum_response.text)
        if not destination.exists():
            download_archive(url, destination, session=client)
        verify_sha256(destination, expected)
        paths.append(destination)
    return paths


def _timestamps_to_utc(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise").astype("int64")
    microseconds = numeric.abs() >= 100_000_000_000_000
    result = pd.Series(pd.NaT, index=numeric.index, dtype="datetime64[ns, UTC]")
    if microseconds.any():
        result.loc[microseconds] = pd.to_datetime(numeric.loc[microseconds], unit="us", utc=True)
    if (~microseconds).any():
        result.loc[~microseconds] = pd.to_datetime(numeric.loc[~microseconds], unit="ms", utc=True)
    return result


def load_binance_5m_archives(paths: Sequence[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"Expected one CSV in Binance archive {path}, found {len(members)}")
            with archive.open(members[0]) as handle:
                frame = pd.read_csv(handle, header=None, names=KLINE_COLUMNS)
        frames.append(frame)
    if not frames:
        raise ValueError("At least one Binance archive is required")

    raw = pd.concat(frames, ignore_index=True)
    out = raw[OUTPUT_COLUMNS].copy()
    out["open_time"] = _timestamps_to_utc(out["open_time"])
    out["close_time"] = _timestamps_to_utc(out["close_time"])
    numeric_cols = ["open", "high", "low", "close", "volume"]
    out[numeric_cols] = out[numeric_cols].apply(pd.to_numeric, errors="raise")
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Binance OHLC prices must be positive")
    if (out["volume"] < 0).any():
        raise ValueError("Binance volume must be non-negative")

    duplicate_mask = out.duplicated("open_time", keep=False)
    if duplicate_mask.any():
        duplicate_rows = out.loc[duplicate_mask]
        for _, group in duplicate_rows.groupby("open_time", sort=False):
            if len(group.drop_duplicates()) != 1:
                raise ValueError("Conflicting Binance candles share the same open_time")
        out = out.drop_duplicates("open_time", keep="first")

    return out.sort_values("open_time").reset_index(drop=True)
