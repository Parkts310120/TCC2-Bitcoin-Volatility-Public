from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tcc2.realized import audit_5m_completeness, build_daily_realized_variance


def _rows_for_day(day: str, previous_close: float, step: float = 0.0005) -> tuple[pd.DataFrame, float]:
    times = pd.date_range(day, periods=288, freq='5min', tz='UTC')
    closes = previous_close * np.exp(step * np.arange(1, 289))
    opens = np.r_[previous_close, closes[:-1]]
    frame = pd.DataFrame({
        'open_time': times,
        'open': opens,
        'high': np.maximum(opens, closes) * 1.001,
        'low': np.minimum(opens, closes) * 0.999,
        'close': closes,
        'volume': 10.0,
        'close_time': times + pd.Timedelta(minutes=5) - pd.Timedelta(microseconds=1),
    })
    return frame, float(closes[-1])


def _two_complete_days() -> pd.DataFrame:
    boundary_time = pd.Timestamp('2023-12-31T23:55:00Z')
    boundary = pd.DataFrame({
        'open_time': [boundary_time], 'open': [99.9], 'high': [100.1], 'low': [99.8],
        'close': [100.0], 'volume': [5.0],
        'close_time': [boundary_time + pd.Timedelta(minutes=5) - pd.Timedelta(microseconds=1)],
    })
    day1, last1 = _rows_for_day('2024-01-01', 100.0)
    day2, _ = _rows_for_day('2024-01-02', last1)
    return pd.concat([boundary, day1, day2], ignore_index=True)


def test_realized_variance_matches_explicit_five_minute_log_return_sum():
    intraday = _two_complete_days()
    daily, report = build_daily_realized_variance(intraday)

    target_day = pd.Timestamp('2024-01-01T00:00:00Z')
    day_rows = intraday[intraday['open_time'].dt.floor('D') == target_day]
    previous_close = 100.0
    closes = np.r_[previous_close, day_rows['close'].to_numpy()]
    expected_rv = float(np.sum(np.diff(np.log(closes)) ** 2))

    row = daily.loc[daily['date'] == target_day].iloc[0]
    assert np.isclose(row['realized_variance'], expected_rv, rtol=1e-12, atol=1e-15)
    assert np.isclose(row['realized_volatility'], np.sqrt(expected_rv))
    assert row['candle_count'] == 288
    assert report.loc[report['date'] == target_day, 'is_valid'].item()


def test_audit_reports_duplicate_timestamp_without_silently_counting_it_twice():
    intraday = _two_complete_days()
    duplicate = intraday[intraday['open_time'] == pd.Timestamp('2024-01-01T00:30:00Z')]
    with_duplicate = pd.concat([intraday, duplicate], ignore_index=True)

    _, report = audit_5m_completeness(with_duplicate)
    row = report.loc[report['date'] == pd.Timestamp('2024-01-01T00:00:00Z')].iloc[0]
    assert row['candle_count'] == 288
    assert row['duplicate_count'] == 1
    assert row['is_valid']


def test_audit_invalidates_287_candle_day():
    intraday = _two_complete_days()
    missing = intraday['open_time'] != pd.Timestamp('2024-01-01T12:00:00Z')
    _, report = audit_5m_completeness(intraday.loc[missing].reset_index(drop=True))
    row = report.loc[report['date'] == pd.Timestamp('2024-01-01T00:00:00Z')].iloc[0]
    assert row['candle_count'] == 287
    assert not row['is_valid']
    assert 'candle_count' in row['reason'] or 'continuity' in row['reason']


def test_missing_previous_2355_boundary_invalidates_following_day():
    intraday = _two_complete_days()
    missing_boundary = intraday['open_time'] != pd.Timestamp('2024-01-01T23:55:00Z')
    _, report = audit_5m_completeness(intraday.loc[missing_boundary].reset_index(drop=True))
    day2 = report.loc[report['date'] == pd.Timestamp('2024-01-02T00:00:00Z')].iloc[0]
    assert not day2['is_valid']
    assert 'previous_boundary' in day2['reason']


def test_invalid_gap_creates_new_segment_instead_of_bridging_daily_returns():
    intraday = _two_complete_days()
    # Remove a middle candle from day 1; day 2 can be a valid new segment because 23:55 exists.
    missing = intraday['open_time'] != pd.Timestamp('2024-01-01T12:00:00Z')
    daily, _ = build_daily_realized_variance(intraday.loc[missing].reset_index(drop=True))
    day2 = daily.loc[daily['date'] == pd.Timestamp('2024-01-02T00:00:00Z')].iloc[0]
    assert pd.isna(day2['daily_log_return'])


def test_realized_builder_rejects_nonpositive_price_and_negative_volume():
    intraday = _two_complete_days()
    bad_price = intraday.copy()
    bad_price.loc[10, 'close'] = 0.0
    with pytest.raises(ValueError, match='positive'):
        build_daily_realized_variance(bad_price)

    bad_volume = intraday.copy()
    bad_volume.loc[10, 'volume'] = -1.0
    with pytest.raises(ValueError, match='volume'):
        build_daily_realized_variance(bad_volume)
