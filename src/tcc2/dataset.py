from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class PreparedSplits:
    train_X: np.ndarray
    train_y: np.ndarray
    val_X: np.ndarray
    val_y: np.ndarray
    test_X: np.ndarray
    test_y: np.ndarray
    feature_scaler: StandardScaler
    target_scaler: StandardScaler


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered frame without shuffling."""
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")
    if len(df) < 3:
        raise ValueError("At least 3 rows are required")

    ordered = df.sort_values("date").reset_index(drop=True) if "date" in df.columns else df.reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    if train_end == 0 or val_end <= train_end or val_end >= n:
        raise ValueError("Split ratios produce an empty partition")

    return (
        ordered.iloc[:train_end].copy().reset_index(drop=True),
        ordered.iloc[train_end:val_end].copy().reset_index(drop=True),
        ordered.iloc[val_end:].copy().reset_index(drop=True),
    )


def prepare_scaled_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    feature_cols: list[str],
    target_col: str,
) -> PreparedSplits:
    """Fit scalers only on train and transform all chronological partitions."""
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    train_X = feature_scaler.fit_transform(train[feature_cols].to_numpy(dtype=float))
    val_X = feature_scaler.transform(val[feature_cols].to_numpy(dtype=float))
    test_X = feature_scaler.transform(test[feature_cols].to_numpy(dtype=float))

    train_y = target_scaler.fit_transform(train[[target_col]].to_numpy(dtype=float))
    val_y = target_scaler.transform(val[[target_col]].to_numpy(dtype=float))
    test_y = target_scaler.transform(test[[target_col]].to_numpy(dtype=float))

    return PreparedSplits(
        train_X=train_X,
        train_y=train_y,
        val_X=val_X,
        val_y=val_y,
        test_X=test_X,
        test_y=test_y,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )


def make_sequences(
    X: np.ndarray,
    y: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create fixed-length sequences where each window predicts the following row."""
    X = np.asarray(X)
    y = np.asarray(y)
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows")
    if len(X) <= lookback:
        raise ValueError("Number of rows must be greater than lookback")

    seq_X = np.stack([X[i - lookback:i] for i in range(lookback, len(X))])
    seq_y = np.stack([y[i] for i in range(lookback, len(y))])
    return seq_X.astype(np.float32), seq_y.astype(np.float32)


@dataclass
class Gate5Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def build_gate5_splits(
    df: pd.DataFrame,
    start_date: str = "2020-01-01",
    end_date: str = "2026-09-30",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    required_feature_cols: list[str] | None = None,
) -> Gate5Splits:
    required = {"date", "realized_variance", "segment_id"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Gate 5 data missing columns: {', '.join(missing)}")
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.floor("D")
    out["realized_variance"] = pd.to_numeric(out["realized_variance"], errors="raise")
    if (out["realized_variance"] <= 0).any():
        raise ValueError("Gate 5 log-RV target requires strictly positive realized_variance")
    out = out.sort_values("date").reset_index(drop=True)

    grouped = out.groupby("segment_id", sort=False)
    out["target_date"] = grouped["date"].shift(-1)
    next_rv = grouped["realized_variance"].shift(-1)
    consecutive = (out["target_date"] - out["date"]) == pd.Timedelta(days=1)
    out["target_log_rv"] = np.where(consecutive, np.log(next_rv), np.nan)

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    start = start.floor("D")
    end = end.floor("D")
    if end <= start:
        raise ValueError("end_date must be after start_date")

    feature_complete = pd.Series(True, index=out.index)
    if required_feature_cols:
        missing_features = sorted(set(required_feature_cols).difference(out.columns))
        if missing_features:
            raise ValueError(f"Gate 5 data missing required features: {', '.join(missing_features)}")
        numeric_features = out[required_feature_cols].apply(pd.to_numeric, errors="coerce")
        feature_complete = pd.Series(
            np.isfinite(numeric_features.to_numpy(dtype=float)).all(axis=1),
            index=out.index,
        )

    eligible = out.loc[
        (out["date"] >= start)
        & (out["date"] <= end)
        & out["target_log_rv"].notna()
        & (out["target_date"] <= end)
        & feature_complete
    ].copy().reset_index(drop=True)
    if len(eligible) < 3:
        raise ValueError("Insufficient eligible Gate 5 rows after target alignment")

    n = len(eligible)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    if train_end == 0 or val_end <= train_end or val_end >= n:
        raise ValueError("Split ratios produce an empty Gate 5 partition")
    return Gate5Splits(
        train=eligible.iloc[:train_end].copy().reset_index(drop=True),
        val=eligible.iloc[train_end:val_end].copy().reset_index(drop=True),
        test=eligible.iloc[val_end:].copy().reset_index(drop=True),
    )


def assign_train_regimes(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    rv_col: str = "realized_variance",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    if rv_col not in train.columns:
        raise ValueError(f"Missing regime variable: {rv_col}")
    q33 = float(train[rv_col].quantile(0.33))
    q67 = float(train[rv_col].quantile(0.67))

    def label(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        values = pd.to_numeric(out[rv_col], errors="raise")
        out["regime"] = np.where(values <= q33, "low", np.where(values >= q67, "high", "medium"))
        return out

    return label(train), label(val), label(test), {"q33": q33, "q67": q67}


def make_segmented_sequences(
    frame: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    required = {"date", "segment_id", target_col, *feature_cols}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Sequence frame missing columns: {', '.join(missing)}")

    ordered = frame.copy()
    ordered["date"] = pd.to_datetime(ordered["date"], utc=True).dt.floor("D")
    ordered = ordered.sort_values("date").reset_index(drop=True)
    discontinuity = (
        ordered["segment_id"].ne(ordered["segment_id"].shift(1))
        | ordered["date"].diff().ne(pd.Timedelta(days=1))
    )
    ordered["_block"] = discontinuity.cumsum()

    xs: list[np.ndarray] = []
    ys: list[list[float]] = []
    origins: list[pd.Timestamp] = []
    for _, block in ordered.groupby("_block", sort=False):
        block = block.reset_index(drop=True)
        if len(block) < lookback:
            continue
        features = block[feature_cols].to_numpy(dtype=float)
        target = block[target_col].to_numpy(dtype=float)
        for end_idx in range(lookback - 1, len(block)):
            window = features[end_idx - lookback + 1 : end_idx + 1]
            y_value = target[end_idx]
            if not np.isfinite(window).all() or not np.isfinite(y_value):
                continue
            xs.append(window)
            ys.append([float(y_value)])
            origins.append(block.loc[end_idx, "date"])

    if not xs:
        return (
            np.empty((0, lookback, len(feature_cols)), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            pd.DatetimeIndex([], tz="UTC"),
        )
    return (
        np.stack(xs).astype(np.float32),
        np.asarray(ys, dtype=np.float32),
        pd.DatetimeIndex(origins),
    )
