from __future__ import annotations

import numpy as np
import pandas as pd

I0_FEATURES = ["realized_variance", "rv_mean_7", "rv_mean_30"]
I1_FEATURES = I0_FEATURES + [
    "daily_log_return",
    "abs_daily_log_return",
    "log_range",
    "volume_log_change",
]
I2_FEATURES = I1_FEATURES + ["fgi_lagged"]

REQUIRED_DAILY = {
    "date",
    "high",
    "low",
    "volume",
    "daily_log_return",
    "realized_variance",
    "segment_id",
}


def _align_fgi(dates: pd.Series, fgi: pd.DataFrame | None) -> pd.Series:
    result = pd.Series(np.nan, index=dates.index, dtype=float)
    if fgi is None or fgi.empty:
        return result
    required = {"date", "sentiment_score"}
    missing = sorted(required.difference(fgi.columns))
    if missing:
        raise ValueError(f"FGI data missing columns: {', '.join(missing)}")

    source = fgi.copy()
    source["date"] = pd.to_datetime(source["date"], utc=True).dt.floor("D")
    source["sentiment_score"] = pd.to_numeric(source["sentiment_score"], errors="coerce")
    if source["date"].duplicated().any():
        raise ValueError("FGI data contains duplicate observation dates")

    target = pd.DataFrame({"date": pd.to_datetime(dates, utc=True).dt.floor("D")}, index=dates.index)
    if "published_at" in source.columns:
        source["published_at"] = pd.to_datetime(source["published_at"], utc=True, errors="coerce")
        merged = target.merge(
            source[["date", "published_at", "sentiment_score"]],
            on="date",
            how="left",
            sort=False,
        )
        cutoff = merged["date"] + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        allowed = merged["published_at"].notna() & (merged["published_at"] <= cutoff)
        values = merged["sentiment_score"].where(allowed)
        values.index = dates.index
        return values.astype(float)

    source["available_date"] = source["date"] + pd.Timedelta(days=1)
    merged = target.merge(
        source[["available_date", "sentiment_score"]],
        left_on="date",
        right_on="available_date",
        how="left",
        sort=False,
    )
    values = merged["sentiment_score"]
    values.index = dates.index
    return values.astype(float)


def build_information_sets(
    daily: pd.DataFrame,
    fgi: pd.DataFrame | None = None,
) -> pd.DataFrame:
    missing = sorted(REQUIRED_DAILY.difference(daily.columns))
    if missing:
        raise ValueError(f"Daily RV data missing columns: {', '.join(missing)}")

    out = daily.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.floor("D")
    out = out.sort_values("date").reset_index(drop=True)
    numeric = ["high", "low", "volume", "daily_log_return", "realized_variance"]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="coerce")
    if (out["realized_variance"] < 0).any():
        raise ValueError("realized_variance must be non-negative")
    if (out[["high", "low"]] <= 0).any().any():
        raise ValueError("Daily high/low must be positive")
    if (out["volume"] < 0).any():
        raise ValueError("Daily volume must be non-negative")

    grouped_rv = out.groupby("segment_id", sort=False)["realized_variance"]
    out["rv_mean_7"] = grouped_rv.transform(lambda s: s.rolling(7, min_periods=1).mean())
    out["rv_mean_30"] = grouped_rv.transform(lambda s: s.rolling(30, min_periods=1).mean())
    out["abs_daily_log_return"] = out["daily_log_return"].abs()
    out["log_range"] = np.log(out["high"] / out["low"])
    out["volume_log_change"] = out.groupby("segment_id", sort=False)["volume"].transform(
        lambda s: np.log1p(s).diff()
    )
    out["fgi_lagged"] = _align_fgi(out["date"], fgi)
    return out
