import numpy as np
import pandas as pd

from tcc2.sources import (
    generate_synthetic_daily,
    parse_binance_klines,
    parse_fear_greed_payload,
)


def test_parse_binance_klines_returns_daily_ohlcv():
    payload = [
        [1704067200000, '100', '110', '95', '105', '1234', 1704153599999, '0', 10, '0', '0', '0'],
        [1704153600000, '105', '112', '100', '108', '1500', 1704239999999, '0', 11, '0', '0', '0'],
    ]
    df = parse_binance_klines(payload)
    assert list(df.columns) == ['date', 'open', 'high', 'low', 'close', 'volume']
    assert len(df) == 2
    assert str(df['date'].dt.tz) == 'UTC'
    assert np.isclose(df.loc[0, 'close'], 105.0)


def test_parse_fear_greed_payload_maps_score_to_minus_one_plus_one():
    payload = {
        'data': [
            {'value': '0', 'timestamp': '1704067200'},
            {'value': '50', 'timestamp': '1704153600'},
            {'value': '100', 'timestamp': '1704240000'},
        ]
    }
    df = parse_fear_greed_payload(payload)
    assert list(df.columns) == ['date', 'fear_greed_value', 'sentiment_score']
    assert np.allclose(df['sentiment_score'].to_numpy(), [-1.0, 0.0, 1.0])
    assert df['date'].is_monotonic_increasing


def test_generate_synthetic_daily_is_deterministic_and_has_expected_schema():
    market1, sentiment1 = generate_synthetic_daily(n=120, seed=7)
    market2, sentiment2 = generate_synthetic_daily(n=120, seed=7)
    pd.testing.assert_frame_equal(market1, market2)
    pd.testing.assert_frame_equal(sentiment1, sentiment2)
    assert len(market1) == 120
    assert len(sentiment1) == 120
    assert {'date', 'open', 'high', 'low', 'close', 'volume'} == set(market1.columns)
    assert {'date', 'fear_greed_value', 'sentiment_score'} == set(sentiment1.columns)
    assert market1[['open', 'high', 'low', 'close']].gt(0).all().all()
