from types import SimpleNamespace

import numpy as np
import pandas as pd


def _frame(n=12):
    dates = pd.date_range('2026-01-01', periods=n, freq='D', tz='UTC')
    x = np.linspace(1.0, 2.0, n)
    return pd.DataFrame({
        'date': dates,
        'target_date': dates + pd.Timedelta(days=1),
        'segment_id': 0,
        'target_log_rv': np.log(0.001 + x * 0.0001),
        'realized_variance': 0.001 + x * 0.0001,
        'rv_mean_7': 0.001 + x * 0.0001,
        'rv_mean_30': 0.001 + x * 0.0001,
        'daily_log_return': x * 0.001,
        'abs_daily_log_return': x * 0.001,
        'log_range': x * 0.01,
        'volume_log_change': x * 0.02,
        'fgi_lagged': 50.0 + x,
        'regime': ['low'] * (n // 3) + ['medium'] * (n // 3) + ['high'] * (n - 2 * (n // 3)),
    })


def test_common_test_origins_use_max_selected_lookback():
    from tcc2.gate6_final import common_test_origins

    test = _frame(12)
    selected = {'lstm': {'lookback': 3}, 'gru': {'lookback': 5}}
    origins = common_test_origins(test, selected)
    assert list(origins) == list(pd.DatetimeIndex(test['date'])[4:])


def test_prediction_frame_restricts_to_common_origins_and_attaches_regime():
    from tcc2.gate6_final import prediction_frame

    test = _frame(8)
    origins = pd.DatetimeIndex(test['date'])
    common = origins[2:6]
    result = SimpleNamespace(
        model='ridge',
        origin_dates=origins,
        target_dates=pd.DatetimeIndex(test['target_date']),
        predictions=np.linspace(0.0011, 0.0018, 8),
        actual_variance=np.linspace(0.0012, 0.0019, 8),
    )
    table = prediction_frame(result, common, test, information_set='I1_MARKET')
    assert list(pd.to_datetime(table['origin_date'], utc=True)) == list(common)
    assert len(table) == 4
    assert table['information_set'].eq('I1_MARKET').all()
    assert table['regime'].notna().all()
    assert np.isfinite(table['qlike_loss']).all()


def test_metrics_regimes_and_dm_holm_are_paired_on_common_sample():
    from tcc2.gate6_final import dm_holm_table, metrics_table, regime_metrics_table

    dates = pd.date_range('2026-01-01', periods=12, freq='D', tz='UTC')
    actual = np.linspace(0.001, 0.002, 12)
    rows = []
    for model, scale in [('a', 1.00), ('b', 1.08), ('c', 0.94)]:
        pred = actual * scale * (1.0 + 0.01 * np.sin(np.arange(12)))
        for i, date in enumerate(dates):
            rows.append({
                'model': model, 'origin_date': date, 'target_date': date + pd.Timedelta(days=1),
                'actual_variance': actual[i], 'prediction': pred[i],
                'regime': ('low' if i < 4 else 'medium' if i < 8 else 'high'),
                'information_set': 'I1_MARKET',
            })
    table = pd.DataFrame(rows)
    metrics = metrics_table(table)
    regimes = regime_metrics_table(table)
    dm = dm_holm_table(table)
    assert set(metrics['model']) == {'a', 'b', 'c'}
    assert len(regimes) == 9
    assert len(dm) == 3
    assert np.all((dm['holm_p_value'] >= 0.0) & (dm['holm_p_value'] <= 1.0))
    assert dm['n'].eq(12).all()
