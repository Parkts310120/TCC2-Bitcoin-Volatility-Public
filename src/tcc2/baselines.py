from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


@dataclass
class ForecastResult:
    model: str
    origin_dates: pd.DatetimeIndex
    target_dates: pd.DatetimeIndex
    predictions: np.ndarray
    actual_variance: np.ndarray | None
    fit_seconds: float = 0.0
    inference_seconds: float = 0.0
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _dates(frame: pd.DataFrame, column: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(frame[column], utc=True))


def _actual(frame: pd.DataFrame) -> np.ndarray | None:
    if "target_log_rv" not in frame.columns:
        return None
    return np.exp(pd.to_numeric(frame["target_log_rv"], errors="raise").to_numpy(dtype=float))


def forecast_persistence(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> ForecastResult:
    del train, val
    predictions = pd.to_numeric(test["realized_variance"], errors="raise").to_numpy(dtype=float)
    if (predictions <= 0).any():
        raise ValueError("Persistence requires positive realized_variance")
    return ForecastResult(
        model="persistence",
        origin_dates=_dates(test, "date"),
        target_dates=_dates(test, "target_date"),
        predictions=predictions,
        actual_variance=_actual(test),
        metadata={"rule": "RV_hat[t+1] = RV[t]"},
    )


def forecast_har_rv(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> ForecastResult:
    feature_cols = ["realized_variance", "rv_mean_7", "rv_mean_30"]
    required = {*feature_cols, "target_log_rv", "date", "target_date"}
    for name, frame in (("train", train), ("val", val), ("test", test)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"HAR {name} data missing columns: {', '.join(missing)}")

    del val
    fit_frame = train.copy()
    X_fit = fit_frame[feature_cols].to_numpy(dtype=float)
    y_fit = np.exp(fit_frame["target_log_rv"].to_numpy(dtype=float))
    X_test = test[feature_cols].to_numpy(dtype=float)
    if not np.isfinite(X_fit).all() or not np.isfinite(y_fit).all() or not np.isfinite(X_test).all():
        raise ValueError("HAR inputs must be finite")

    start = perf_counter()
    estimator = LinearRegression().fit(X_fit, y_fit)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    raw_predictions = estimator.predict(X_test)
    inference_seconds = perf_counter() - start
    floor_count = int((raw_predictions < 1e-12).sum())
    predictions = np.maximum(raw_predictions, 1e-12)
    return ForecastResult(
        model="har_rv",
        origin_dates=_dates(test, "date"),
        target_dates=_dates(test, "target_date"),
        predictions=predictions,
        actual_variance=_actual(test),
        fit_seconds=fit_seconds,
        inference_seconds=inference_seconds,
        metadata={
            "feature_cols": feature_cols,
            "fit_rows": int(len(fit_frame)),
            "positive_floor_count": floor_count,
            "intercept": float(estimator.intercept_),
            "coef": estimator.coef_.astype(float).tolist(),
        },
    )


def forecast_tabular(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    model: str,
    scaler_train_only: bool = True,
) -> ForecastResult:
    del val
    if not scaler_train_only:
        raise ValueError("Gate 5 requires scaler_train_only=True")
    if model not in {"ridge", "linear_svr"}:
        raise ValueError("model must be 'ridge' or 'linear_svr'")
    required = {*feature_cols, "target_log_rv", "date", "target_date"}
    for name, frame in (("train", train), ("test", test)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{model} {name} data missing columns: {', '.join(missing)}")

    X_train = train[feature_cols].to_numpy(dtype=float)
    X_test = test[feature_cols].to_numpy(dtype=float)
    y_train = train["target_log_rv"].to_numpy(dtype=float)
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all() or not np.isfinite(y_train).all():
        raise ValueError(f"{model} inputs must be finite")
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    estimator = Ridge(alpha=1.0) if model == "ridge" else SVR(kernel="linear", C=1.0, epsilon=0.1)

    start = perf_counter()
    estimator.fit(X_train_scaled, y_train)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    log_predictions = estimator.predict(X_test_scaled)
    predictions = np.exp(log_predictions)
    inference_seconds = perf_counter() - start
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise RuntimeError(f"{model} produced invalid variance forecasts")
    return ForecastResult(
        model=model,
        origin_dates=_dates(test, "date"),
        target_dates=_dates(test, "target_date"),
        predictions=predictions,
        actual_variance=_actual(test),
        fit_seconds=fit_seconds,
        inference_seconds=inference_seconds,
        metadata={
            "feature_cols": list(feature_cols),
            "feature_scaler_mean": scaler.mean_.astype(float).tolist(),
            "train_rows": int(len(train)),
            "target_transform": "log(RV) -> exp(prediction)",
        },
    )


def forecast_garch(
    train_returns: pd.Series,
    forecast_origins: pd.DatetimeIndex,
    model: str = "garch",
) -> ForecastResult:
    if model not in {"garch", "egarch"}:
        raise ValueError("model must be 'garch' or 'egarch'")
    try:
        from arch import arch_model
    except ImportError as exc:
        raise RuntimeError("arch package is required for GARCH/EGARCH") from exc

    returns = pd.Series(train_returns, copy=True).dropna()
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("GARCH return history must use a DatetimeIndex")
    index = pd.to_datetime(returns.index, utc=True)
    returns.index = index
    returns = returns.sort_index().astype(float)
    origins = pd.DatetimeIndex(pd.to_datetime(forecast_origins, utc=True)).sort_values()
    if len(returns) < 30:
        raise ValueError("GARCH requires at least 30 history observations")

    predictions: list[float] = []
    warnings_out: list[str] = []
    total_fit = 0.0
    total_inference = 0.0
    convergence_flags: list[int] = []
    for origin in origins:
        history = returns.loc[returns.index <= origin]
        if len(history) < 30:
            raise ValueError(f"GARCH history before {origin} has fewer than 30 observations")
        percent_returns = history.to_numpy(dtype=float) * 100.0
        kwargs = dict(mean="Zero", p=1, q=1, dist="normal", rescale=False)
        if model == "garch":
            estimator = arch_model(percent_returns, vol="GARCH", o=0, **kwargs)
        else:
            estimator = arch_model(percent_returns, vol="EGARCH", o=1, **kwargs)
        start = perf_counter()
        fitted = estimator.fit(disp="off", show_warning=False)
        total_fit += perf_counter() - start
        flag = int(getattr(fitted, "convergence_flag", 0))
        convergence_flags.append(flag)
        if flag != 0:
            raise RuntimeError(f"{model} convergence failure at forecast origin {origin}: flag={flag}")
        start = perf_counter()
        variance_percent = float(fitted.forecast(horizon=1, reindex=False).variance.values[-1, 0])
        total_inference += perf_counter() - start
        variance = variance_percent / 10_000.0
        if not np.isfinite(variance) or variance <= 0:
            raise RuntimeError(f"{model} produced invalid variance at forecast origin {origin}")
        predictions.append(variance)

    return ForecastResult(
        model=model,
        origin_dates=origins,
        target_dates=origins + pd.Timedelta(days=1),
        predictions=np.asarray(predictions, dtype=float),
        actual_variance=None,
        fit_seconds=total_fit,
        inference_seconds=total_inference,
        metadata={
            "specification": "GARCH(1,1)" if model == "garch" else "EGARCH(1,1) with one asymmetric term",
            "return_scale_during_fit": "percent",
            "convergence_flags": convergence_flags,
        },
        warnings=warnings_out,
    )
