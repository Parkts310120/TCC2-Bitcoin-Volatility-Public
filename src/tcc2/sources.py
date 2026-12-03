from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
FEAR_GREED_URL = "https://api.alternative.me/fng/"


def parse_binance_klines(payload: list) -> pd.DataFrame:
    rows = []
    for item in payload:
        if len(item) < 6:
            raise ValueError("Invalid Binance kline payload")
        rows.append(
            {
                "date": pd.to_datetime(int(item[0]), unit="ms", utc=True),
                "open": float(item[1]),
                "high": float(item[2]),
                "low": float(item[3]),
                "close": float(item[4]),
                "volume": float(item[5]),
            }
        )
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])


def fetch_binance_daily(
    start_date: str,
    end_date: str | None = None,
    symbol: str = "BTCUSDT",
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch daily Spot klines from Binance using public REST pagination."""
    client = session or requests.Session()
    start = pd.Timestamp(start_date, tz="UTC") if pd.Timestamp(start_date).tzinfo is None else pd.Timestamp(start_date).tz_convert("UTC")
    if end_date is None:
        end = pd.Timestamp(datetime.now(timezone.utc)).floor("D")
    else:
        end_ts = pd.Timestamp(end_date)
        end = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    if start >= end:
        raise ValueError("start_date must be before end_date")

    cursor_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    chunks: list[pd.DataFrame] = []

    while cursor_ms < end_ms:
        params = {
            "symbol": symbol,
            "interval": "1d",
            "startTime": cursor_ms,
            "endTime": end_ms,
            "limit": 1000,
        }
        response = client.get(BINANCE_KLINES_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Binance response: {payload!r}")
        if not payload:
            break
        chunk = parse_binance_klines(payload)
        chunks.append(chunk)
        next_ms = int(payload[-1][0]) + 86_400_000
        if next_ms <= cursor_ms:
            raise RuntimeError("Binance pagination did not advance")
        cursor_ms = next_ms
        if len(payload) < 1000:
            break

    if not chunks:
        raise RuntimeError("Binance returned no BTCUSDT daily candles for the requested period")
    out = pd.concat(chunks, ignore_index=True)
    out = out.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return out[out["date"] < end].reset_index(drop=True)


def parse_fear_greed_payload(payload: dict) -> pd.DataFrame:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ValueError("Invalid Fear & Greed payload")
    rows = []
    for item in data:
        value = float(item["value"])
        date = pd.to_datetime(int(item["timestamp"]), unit="s", utc=True).floor("D")
        score = float(np.clip((value - 50.0) / 50.0, -1.0, 1.0))
        rows.append({"date": date, "fear_greed_value": value, "sentiment_score": score})
    out = pd.DataFrame(rows, columns=["date", "fear_greed_value", "sentiment_score"])
    return out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def fetch_fear_greed(*, session: requests.Session | None = None) -> pd.DataFrame:
    """Fetch all available daily Crypto Fear & Greed observations."""
    client = session or requests.Session()
    response = client.get(FEAR_GREED_URL, params={"limit": 0, "format": "json"}, timeout=30)
    response.raise_for_status()
    out = parse_fear_greed_payload(response.json())
    if out.empty:
        raise RuntimeError("Fear & Greed API returned no observations")
    return out


def generate_synthetic_daily(n: int = 500, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic non-academic data for offline smoke testing only."""
    if n < 60:
        raise ValueError("Synthetic dataset requires at least 60 rows")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")

    sentiment = np.empty(n)
    sentiment[0] = 0.0
    for i in range(1, n):
        sentiment[i] = np.clip(0.88 * sentiment[i - 1] + rng.normal(0, 0.18), -1, 1)

    volatility = 0.012 + 0.020 * np.abs(sentiment) + rng.uniform(0.0, 0.007, size=n)
    returns = 0.0004 + 0.002 * sentiment + rng.normal(0, volatility)
    close = 20_000.0 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    intraday = np.maximum(np.abs(rng.normal(0.012, 0.006, size=n)), 0.003)
    high = np.maximum(open_, close) * (1 + intraday)
    low = np.minimum(open_, close) * np.maximum(1 - intraday, 0.01)
    volume = rng.lognormal(mean=15.3 + 0.5 * np.abs(sentiment), sigma=0.35, size=n)

    market = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    fng_value = np.clip(np.round(50 + 50 * sentiment), 0, 100)
    sentiment_df = pd.DataFrame(
        {
            "date": dates,
            "fear_greed_value": fng_value.astype(float),
            "sentiment_score": sentiment.astype(float),
        }
    )
    return market, sentiment_df
