from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_OHLCV = {"date", "open", "high", "low", "close", "volume"}


def build_market_features(
    df: pd.DataFrame,
    vol_window: int = 7,
    *,
    drop_target_na: bool = True,
) -> pd.DataFrame:
    """Build leakage-safe daily market features and a next-day volatility target."""
    missing = sorted(REQUIRED_OHLCV.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {', '.join(missing)}")
    if vol_window < 2:
        raise ValueError("vol_window must be >= 2")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True)
    out = out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    numeric = ["open", "high", "low", "close", "volume"]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=numeric)
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (out["volume"] < 0).any():
        raise ValueError("volume must be non-negative")

    out["log_return"] = np.log(out["close"]).diff()
    out["range_pct"] = (out["high"] - out["low"]) / out["close"]
    out["volume_log_change"] = np.log1p(out["volume"]).diff()

    ma7 = out["close"].rolling(7).mean()
    ma30 = out["close"].rolling(30).mean()
    out["ma7_gap"] = out["close"] / ma7 - 1.0
    out["ma30_gap"] = out["close"] / ma30 - 1.0
    out["realized_vol_7"] = out["log_return"].rolling(vol_window).std(ddof=0)
    out["realized_vol_30"] = out["log_return"].rolling(30).std(ddof=0)
    out["target_volatility"] = out["realized_vol_7"].shift(-1)

    feature_cols = [
        "log_return",
        "range_pct",
        "volume_log_change",
        "ma7_gap",
        "ma30_gap",
        "realized_vol_7",
        "realized_vol_30",
    ]
    out = out.replace([np.inf, -np.inf], np.nan)
    subset = feature_cols + (["target_volatility"] if drop_target_na else [])
    out = out.dropna(subset=subset).reset_index(drop=True)
    return out
