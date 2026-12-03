from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_INTRADAY = {"open_time", "open", "high", "low", "close", "volume", "close_time"}
FIVE_MINUTES = pd.Timedelta(minutes=5)


def _validate_intraday(df: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_INTRADAY.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required intraday columns: {', '.join(missing)}")
    out = df.copy()
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True)
    out["close_time"] = pd.to_datetime(out["close_time"], utc=True)
    numeric = ["open", "high", "low", "close", "volume"]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="raise")
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Intraday OHLC prices must be positive")
    if (out["volume"] < 0).any():
        raise ValueError("Intraday volume must be non-negative")
    return out.sort_values("open_time").reset_index(drop=True)


def audit_5m_completeness(
    df: pd.DataFrame,
    expected_per_day: int = 288,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if expected_per_day < 1:
        raise ValueError("expected_per_day must be positive")
    original = _validate_intraday(df)

    duplicate_counts = (
        original.assign(date=original["open_time"].dt.floor("D"))
        .groupby("date", sort=True)
        .size()
        - original.assign(date=original["open_time"].dt.floor("D"))
        .groupby("date", sort=True)["open_time"]
        .nunique()
    )

    duplicate_mask = original.duplicated("open_time", keep=False)
    if duplicate_mask.any():
        for _, group in original.loc[duplicate_mask].groupby("open_time", sort=False):
            if len(group.drop_duplicates()) != 1:
                raise ValueError("Conflicting intraday candles share the same open_time")
    cleaned = original.drop_duplicates("open_time", keep="first").sort_values("open_time").reset_index(drop=True)
    cleaned["date"] = cleaned["open_time"].dt.floor("D")
    available = set(cleaned["open_time"].tolist())

    report_rows: list[dict] = []
    for date, group in cleaned.groupby("date", sort=True):
        timestamps = group["open_time"].sort_values().reset_index(drop=True)
        expected = pd.date_range(date, periods=expected_per_day, freq="5min", tz="UTC")
        candle_count = int(timestamps.nunique())
        exact_grid = candle_count == expected_per_day and timestamps.equals(pd.Series(expected))
        previous_boundary_ok = (date - FIVE_MINUTES) in available
        reasons: list[str] = []
        if candle_count != expected_per_day:
            reasons.append(f"candle_count={candle_count}")
        if not exact_grid:
            reasons.append("continuity")
        if not previous_boundary_ok:
            reasons.append("previous_boundary")
        report_rows.append(
            {
                "date": date,
                "candle_count": candle_count,
                "duplicate_count": int(duplicate_counts.get(date, 0)),
                "continuity_ok": bool(exact_grid),
                "previous_boundary_ok": bool(previous_boundary_ok),
                "is_valid": not reasons,
                "reason": ";".join(reasons),
            }
        )

    report = pd.DataFrame(report_rows).sort_values("date").reset_index(drop=True)
    return cleaned.drop(columns=["date"]), report


def build_daily_realized_variance(
    df: pd.DataFrame,
    expected_per_day: int = 288,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cleaned, report = audit_5m_completeness(df, expected_per_day=expected_per_day)
    cleaned = cleaned.copy()
    cleaned["date"] = cleaned["open_time"].dt.floor("D")
    valid_dates = report.loc[report["is_valid"], "date"].sort_values().tolist()
    close_by_time = cleaned.set_index("open_time")["close"]

    rows: list[dict] = []
    segment_id = -1
    previous_valid_date: pd.Timestamp | None = None
    for date in valid_dates:
        if previous_valid_date is None or date - previous_valid_date != pd.Timedelta(days=1):
            segment_id += 1
        group = cleaned.loc[cleaned["date"] == date].sort_values("open_time")
        previous_close = float(close_by_time.loc[date - FIVE_MINUTES])
        closes = np.r_[previous_close, group["close"].to_numpy(dtype=float)]
        returns = np.diff(np.log(closes))
        rv = float(np.sum(returns ** 2))
        rows.append(
            {
                "date": date,
                "open": float(group.iloc[0]["open"]),
                "high": float(group["high"].max()),
                "low": float(group["low"].min()),
                "close": float(group.iloc[-1]["close"]),
                "volume": float(group["volume"].sum()),
                "realized_variance": rv,
                "realized_volatility": float(np.sqrt(rv)),
                "candle_count": int(len(group)),
                "segment_id": segment_id,
            }
        )
        previous_valid_date = date

    daily = pd.DataFrame(rows)
    if daily.empty:
        daily = pd.DataFrame(
            columns=[
                "date", "open", "high", "low", "close", "volume", "realized_variance",
                "realized_volatility", "candle_count", "segment_id", "daily_log_return",
            ]
        )
        return daily, report

    daily["daily_log_return"] = daily.groupby("segment_id", sort=False)["close"].transform(
        lambda series: np.log(series).diff()
    )
    ordered = [
        "date", "open", "high", "low", "close", "volume", "daily_log_return",
        "realized_variance", "realized_volatility", "candle_count", "segment_id",
    ]
    return daily[ordered].reset_index(drop=True), report
