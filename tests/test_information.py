from __future__ import annotations

import numpy as np
import pandas as pd

from tcc2.information import I0_FEATURES, I1_FEATURES, I2_FEATURES, build_information_sets


def _daily_frame(n: int = 40) -> pd.DataFrame:
    dates = pd.date_range('2024-01-01', periods=n, freq='D', tz='UTC')
    close = 100.0 * np.exp(np.linspace(0.0, 0.20, n))
    open_ = np.r_[100.0, close[:-1]]
    rv = np.linspace(0.0001, 0.004, n)
    return pd.DataFrame({
        'date': dates,
        'open': open_,
        'high': np.maximum(open_, close) * 1.02,
        'low': np.minimum(open_, close) * 0.98,
        'close': close,
        'volume': np.linspace(1000.0, 2000.0, n),
        'daily_log_return': np.log(close / open_),
        'realized_variance': rv,
        'realized_volatility': np.sqrt(rv),
        'candle_count': 288,
        'segment_id': 0,
    })


def test_information_sets_are_nested_backward_looking_and_do_not_create_target():
    daily = _daily_frame()
    out = build_information_sets(daily)

    assert set(I0_FEATURES).issubset(I1_FEATURES)
    assert set(I1_FEATURES).issubset(I2_FEATURES)
    assert not any(col.startswith('target') for col in out.columns)

    row = out.loc[out['date'] == pd.Timestamp('2024-01-30T00:00:00Z')].iloc[0]
    source = daily.set_index('date')['realized_variance']
    assert np.isclose(row['rv_mean_7'], source.loc[:row['date']].tail(7).mean())
    assert np.isclose(row['rv_mean_30'], source.loc[:row['date']].tail(30).mean())

    changed_future = daily.copy()
    changed_future.loc[changed_future['date'] > row['date'], 'realized_variance'] = 999.0
    changed = build_information_sets(changed_future)
    changed_row = changed.loc[changed['date'] == row['date']].iloc[0]
    for col in I1_FEATURES:
        a, b = row[col], changed_row[col]
        assert (pd.isna(a) and pd.isna(b)) or np.isclose(a, b)


def test_fgi_without_publication_timestamp_is_lagged_one_calendar_day_and_not_future_filled():
    daily = _daily_frame(5)
    fgi = pd.DataFrame({
        'date': pd.to_datetime(['2024-01-01', '2024-01-03', '2024-01-04'], utc=True),
        'sentiment_score': [0.10, 0.30, 0.40],
    })
    out = build_information_sets(daily, fgi)
    scores = out.set_index('date')['fgi_lagged']

    assert pd.isna(scores.loc[pd.Timestamp('2024-01-01T00:00:00Z')])
    assert np.isclose(scores.loc[pd.Timestamp('2024-01-02T00:00:00Z')], 0.10)
    assert pd.isna(scores.loc[pd.Timestamp('2024-01-03T00:00:00Z')])
    assert np.isclose(scores.loc[pd.Timestamp('2024-01-04T00:00:00Z')], 0.30)
    assert np.isclose(scores.loc[pd.Timestamp('2024-01-05T00:00:00Z')], 0.40)


def test_explicit_publication_timestamp_allows_same_day_value_if_available_before_cutoff():
    daily = _daily_frame(3)
    fgi = pd.DataFrame({
        'date': pd.to_datetime(['2024-01-02', '2024-01-03'], utc=True),
        'published_at': pd.to_datetime(['2024-01-02T12:00:00Z', '2024-01-04T01:00:00Z'], utc=True),
        'sentiment_score': [0.55, 0.90],
    })
    out = build_information_sets(daily, fgi)
    scores = out.set_index('date')['fgi_lagged']

    assert np.isclose(scores.loc[pd.Timestamp('2024-01-02T00:00:00Z')], 0.55)
    # Jan-03 observation was published only on Jan-04, so it cannot enter Jan-03 forecast origin.
    assert pd.isna(scores.loc[pd.Timestamp('2024-01-03T00:00:00Z')])


def test_rolling_features_do_not_bridge_segment_gap():
    daily = _daily_frame(12)
    daily.loc[daily.index >= 6, 'segment_id'] = 1
    out = build_information_sets(daily)
    first_new_segment = out.loc[out['segment_id'] == 1].iloc[0]
    assert np.isclose(first_new_segment['rv_mean_7'], first_new_segment['realized_variance'])
    assert pd.isna(first_new_segment['volume_log_change'])
