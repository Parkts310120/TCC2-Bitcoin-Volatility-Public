import numpy as np
import pandas as pd

from tcc2.features import build_market_features


def _market_frame(n=50):
    dates = pd.date_range('2024-01-01', periods=n, freq='D', tz='UTC')
    close = pd.Series(np.linspace(100.0, 150.0, n))
    return pd.DataFrame({
        'date': dates,
        'open': close.values - 1,
        'high': close.values + 2,
        'low': close.values - 2,
        'close': close.values,
        'volume': np.linspace(1000, 2000, n),
    })


def test_build_market_features_creates_required_columns_and_forward_target():
    source = _market_frame(60)
    out = build_market_features(source, vol_window=7)

    expected = {
        'log_return', 'range_pct', 'volume_log_change', 'ma7_gap', 'ma30_gap',
        'realized_vol_7', 'realized_vol_30', 'target_volatility'
    }
    assert expected.issubset(out.columns)
    assert out['date'].is_monotonic_increasing
    assert out['date'].is_unique
    assert np.isfinite(out[list(expected - {'target_volatility'})].to_numpy()).all()

    # Target at row t must equal realized vol at the following surviving calendar row.
    raw = build_market_features(source, vol_window=7, drop_target_na=False)
    valid = raw['target_volatility'].notna()
    assert np.allclose(
        raw.loc[valid, 'target_volatility'].to_numpy(),
        raw['realized_vol_7'].shift(-1).loc[valid].to_numpy(),
    )


def test_build_market_features_rejects_missing_ohlcv_columns():
    bad = _market_frame(40).drop(columns=['volume'])
    try:
        build_market_features(bad)
    except ValueError as exc:
        assert 'volume' in str(exc)
    else:
        raise AssertionError('Expected ValueError for missing volume column')
