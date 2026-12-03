import numpy as np
import pandas as pd

from tcc2.dataset import chronological_split, make_sequences, prepare_scaled_splits


def _frame(n=100):
    return pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=n, freq='D', tz='UTC'),
        'f1': np.arange(n, dtype=float),
        'f2': np.arange(n, dtype=float) * 10.0,
        'target': np.arange(n, dtype=float) + 0.5,
    })


def test_chronological_split_preserves_order_and_has_no_overlap():
    df = _frame(100)
    train, val, test = chronological_split(df, train_ratio=0.70, val_ratio=0.15)
    assert [len(train), len(val), len(test)] == [70, 15, 15]
    assert train['date'].max() < val['date'].min() < test['date'].min()
    assert train.index.is_unique and val.index.is_unique and test.index.is_unique


def test_prepare_scaled_splits_fits_scalers_on_train_only():
    df = _frame(100)
    train, val, test = chronological_split(df)
    prepared = prepare_scaled_splits(
        train, val, test,
        feature_cols=['f1', 'f2'],
        target_col='target',
    )
    expected_feature_mean = train[['f1', 'f2']].mean().to_numpy()
    expected_target_mean = train[['target']].mean().to_numpy()
    assert np.allclose(prepared.feature_scaler.mean_, expected_feature_mean)
    assert np.allclose(prepared.target_scaler.mean_, expected_target_mean)
    assert prepared.train_X.shape == (70, 2)
    assert prepared.test_y.shape == (15, 1)


def test_make_sequences_returns_expected_shapes_and_alignment():
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.arange(20, dtype=float).reshape(-1, 1)
    seq_X, seq_y = make_sequences(X, y, lookback=5)
    assert seq_X.shape == (15, 5, 2)
    assert seq_y.shape == (15, 1)
    assert np.array_equal(seq_X[0], X[:5])
    assert np.array_equal(seq_y[0], y[5])


def test_make_sequences_rejects_insufficient_rows():
    X = np.ones((5, 2))
    y = np.ones((5, 1))
    try:
        make_sequences(X, y, lookback=5)
    except ValueError as exc:
        assert 'lookback' in str(exc).lower()
    else:
        raise AssertionError('Expected ValueError')
