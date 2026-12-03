from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcc2.baselines import (
    forecast_garch,
    forecast_har_rv,
    forecast_persistence,
    forecast_tabular,
)


def _model_frame(n: int = 120) -> pd.DataFrame:
    dates = pd.date_range('2020-01-01', periods=n, freq='D', tz='UTC')
    rv = 0.001 + 0.00001 * np.arange(n) + 0.00015 * (1 + np.sin(np.arange(n) / 5.0))
    series = pd.Series(rv)
    frame = pd.DataFrame({
        'date': dates,
        'target_date': dates + pd.Timedelta(days=1),
        'realized_variance': rv,
        'rv_mean_7': series.rolling(7, min_periods=1).mean(),
        'rv_mean_30': series.rolling(30, min_periods=1).mean(),
        'f1': np.linspace(-1.0, 1.0, n),
        'f2': np.cos(np.arange(n) / 8.0),
    })
    next_rv = pd.Series(rv).shift(-1)
    frame['target_log_rv'] = np.log(next_rv)
    return frame.iloc[:-1].reset_index(drop=True)


def _split_frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = _model_frame()
    return frame.iloc[:70].copy(), frame.iloc[70:95].copy(), frame.iloc[95:].copy()


def test_persistence_predicts_next_day_with_current_realized_variance():
    train, val, test = _split_frame()
    result = forecast_persistence(train, val, test)
    assert result.model == 'persistence'
    assert np.allclose(result.predictions, test['realized_variance'])
    assert list(result.origin_dates) == list(test['date'])
    assert list(result.target_dates) == list(test['target_date'])
    assert np.allclose(result.actual_variance, np.exp(test['target_log_rv']))


def test_har_rv_returns_positive_aligned_forecasts_using_only_har_terms():
    train, val, test = _split_frame()
    result = forecast_har_rv(train, val, test)
    assert result.model == 'har_rv'
    assert len(result.predictions) == len(test)
    assert (result.predictions > 0).all()
    assert list(result.target_dates) == list(test['target_date'])
    assert result.metadata['feature_cols'] == ['realized_variance', 'rv_mean_7', 'rv_mean_30']


def test_tabular_ridge_and_linear_svr_fit_feature_scaler_on_train_only():
    train, val, test = _split_frame()
    val[['f1', 'f2']] = 10_000.0
    for model in ('ridge', 'linear_svr'):
        result = forecast_tabular(train, val, test, ['f1', 'f2'], model=model)
        assert result.model == model
        assert len(result.predictions) == len(test)
        assert (result.predictions > 0).all()
        assert np.allclose(result.metadata['feature_scaler_mean'], train[['f1', 'f2']].mean().to_numpy())
        assert list(result.target_dates) == list(test['target_date'])


def test_garch_and_egarch_return_positive_one_step_variance_forecasts():
    rng = np.random.default_rng(123)
    dates = pd.date_range('2020-01-01', periods=300, freq='D', tz='UTC')
    returns = pd.Series(rng.normal(0.0, 0.015, size=len(dates)), index=dates)
    origins = pd.DatetimeIndex(dates[-3:])

    for model in ('garch', 'egarch'):
        result = forecast_garch(returns, origins, model=model)
        assert result.model == model
        assert len(result.predictions) == 3
        assert np.isfinite(result.predictions).all()
        assert (result.predictions > 0).all()
        assert list(result.origin_dates) == list(origins)
        assert list(result.target_dates) == list(origins + pd.Timedelta(days=1))


def test_garch_fails_closed_on_insufficient_history_or_unknown_model():
    dates = pd.date_range('2020-01-01', periods=20, freq='D', tz='UTC')
    returns = pd.Series(np.linspace(-0.01, 0.01, 20), index=dates)
    with pytest.raises(ValueError, match='history'):
        forecast_garch(returns, pd.DatetimeIndex([dates[-1]]), model='garch')
    with pytest.raises(ValueError, match='model'):
        forecast_garch(pd.concat([returns] * 3, ignore_index=True), pd.DatetimeIndex([dates[-1]]), model='other')



def test_har_rv_primary_fit_uses_train_only_not_validation():
    train, val, test = _split_frame()
    val_extreme = val.copy()
    val_extreme[['realized_variance', 'rv_mean_7', 'rv_mean_30']] *= 1000.0
    val_extreme['target_log_rv'] += np.log(1000.0)
    reference = forecast_har_rv(train, val, test)
    perturbed = forecast_har_rv(train, val_extreme, test)
    assert np.allclose(reference.predictions, perturbed.predictions)
    assert reference.metadata['fit_rows'] == len(train)
