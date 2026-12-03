from __future__ import annotations

import numpy as np
import pandas as pd

from tcc2.dataset import (
    assign_train_regimes,
    build_gate5_splits,
    make_segmented_sequences,
    prepare_scaled_splits,
)


def _frame(n: int = 120, start: str = '2019-12-15') -> pd.DataFrame:
    dates = pd.date_range(start, periods=n, freq='D', tz='UTC')
    rv = np.linspace(0.001, 0.010, n)
    return pd.DataFrame({
        'date': dates,
        'realized_variance': rv,
        'f1': np.arange(n, dtype=float),
        'f2': np.arange(n, dtype=float) * 2.0,
        'segment_id': 0,
    })


def test_build_gate5_splits_clips_main_sample_and_aligns_next_day_log_rv_target():
    df = _frame()
    splits = build_gate5_splits(
        df,
        start_date='2020-01-01',
        end_date='2020-03-31',
        train_ratio=0.70,
        val_ratio=0.15,
    )
    combined = pd.concat([splits.train, splits.val, splits.test], ignore_index=True)

    assert combined['date'].min() >= pd.Timestamp('2020-01-01T00:00:00Z')
    assert combined['target_date'].max() <= pd.Timestamp('2020-03-31T00:00:00Z')
    assert (combined['target_date'] > combined['date']).all()
    assert (combined['target_date'] - combined['date'] == pd.Timedelta(days=1)).all()

    source = df.set_index('date')['realized_variance']
    expected = combined['target_date'].map(source)
    assert np.allclose(np.exp(combined['target_log_rv']), expected)
    assert splits.train['date'].max() < splits.val['date'].min() < splits.test['date'].min()


def test_gate5_target_never_crosses_segment_or_calendar_gap():
    df = _frame(12, start='2020-01-01')
    df.loc[df.index >= 6, 'segment_id'] = 1
    df = df.drop(index=8).reset_index(drop=True)  # calendar gap inside segment 1
    splits = build_gate5_splits(df, start_date='2020-01-01', end_date='2020-01-12')
    combined = pd.concat([splits.train, splits.val, splits.test], ignore_index=True)
    assert (combined['target_date'] - combined['date'] == pd.Timedelta(days=1)).all()
    original_segments = df.set_index('date')['segment_id']
    assert (combined['segment_id'].to_numpy() == combined['target_date'].map(original_segments).to_numpy()).all()


def test_regime_thresholds_are_fit_on_train_only_and_reused():
    df = _frame(100, start='2020-01-01')
    splits = build_gate5_splits(df, start_date='2020-01-01', end_date='2020-04-09')
    train, val, test, thresholds = assign_train_regimes(splits.train, splits.val, splits.test)

    assert np.isclose(thresholds['q33'], splits.train['realized_variance'].quantile(0.33))
    assert np.isclose(thresholds['q67'], splits.train['realized_variance'].quantile(0.67))
    assert set(train['regime']).issubset({'low', 'medium', 'high'})
    assert set(val['regime']).issubset({'low', 'medium', 'high'})
    assert set(test['regime']).issubset({'low', 'medium', 'high'})
    assert test.iloc[-1]['regime'] == 'high'


def test_existing_scalers_still_fit_train_only_for_gate5_target():
    df = _frame(100, start='2020-01-01')
    splits = build_gate5_splits(df, start_date='2020-01-01', end_date='2020-04-09')
    prepared = prepare_scaled_splits(
        splits.train,
        splits.val,
        splits.test,
        feature_cols=['f1', 'f2'],
        target_col='target_log_rv',
    )
    assert np.allclose(prepared.feature_scaler.mean_, splits.train[['f1', 'f2']].mean().to_numpy())
    assert np.allclose(prepared.target_scaler.mean_, splits.train[['target_log_rv']].mean().to_numpy())


def test_segmented_sequence_window_ends_on_forecast_origin_and_never_crosses_gap():
    dates = pd.to_datetime([
        '2020-01-01', '2020-01-02', '2020-01-03', '2020-01-04',
        '2020-01-06', '2020-01-07', '2020-01-08', '2020-01-09',
    ], utc=True)
    frame = pd.DataFrame({
        'date': dates,
        'f1': np.arange(8, dtype=float),
        'target_log_rv': np.arange(8, dtype=float) + 100.0,
        'segment_id': 0,
    })
    X, y, origins = make_segmented_sequences(frame, ['f1'], 'target_log_rv', lookback=3)

    assert X.shape == (4, 3, 1)
    assert y.shape == (4, 1)
    assert list(origins) == [
        pd.Timestamp('2020-01-03T00:00:00Z'),
        pd.Timestamp('2020-01-04T00:00:00Z'),
        pd.Timestamp('2020-01-08T00:00:00Z'),
        pd.Timestamp('2020-01-09T00:00:00Z'),
    ]
    assert np.array_equal(X[0, :, 0], [0.0, 1.0, 2.0])
    assert y[0, 0] == 102.0


def test_build_gate5_splits_common_sample_filters_feature_gap_after_target_alignment():
    dates = pd.date_range('2024-01-01', periods=10, freq='D', tz='UTC')
    frame = pd.DataFrame({
        'date': dates,
        'realized_variance': np.linspace(0.001, 0.010, len(dates)),
        'segment_id': 0,
        'fgi_lagged': np.linspace(-0.5, 0.5, len(dates)),
    })
    frame.loc[4, 'fgi_lagged'] = np.nan

    splits = build_gate5_splits(
        frame,
        start_date='2024-01-01',
        end_date='2024-01-10',
        required_feature_cols=['fgi_lagged'],
    )
    combined = pd.concat([splits.train, splits.val, splits.test], ignore_index=True)

    assert dates[4] not in set(combined['date'])
    prior = combined.loc[combined['date'] == dates[3]].iloc[0]
    assert prior['target_date'] == dates[4]
    assert np.isclose(prior['target_log_rv'], np.log(frame.loc[4, 'realized_variance']))
