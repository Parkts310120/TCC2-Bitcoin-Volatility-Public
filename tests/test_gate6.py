from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcc2.information import I0_FEATURES, I1_FEATURES, I2_FEATURES


def _frame(start: str, n: int, *, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n, freq='D', tz='UTC')
    rv = 0.0005 + np.abs(rng.normal(0.0, 0.0002, n))
    daily_return = rng.normal(0.0, 0.02, n)
    frame = pd.DataFrame({
        'date': dates,
        'target_date': dates + pd.Timedelta(days=1),
        'segment_id': 0,
        'realized_variance': rv,
        'rv_mean_7': pd.Series(rv).rolling(7, min_periods=1).mean(),
        'rv_mean_30': pd.Series(rv).rolling(30, min_periods=1).mean(),
        'daily_log_return': daily_return,
        'abs_daily_log_return': np.abs(daily_return),
        'log_range': np.abs(rng.normal(0.03, 0.01, n)),
        'volume_log_change': rng.normal(0.0, 0.2, n),
        'fgi_lagged': rng.uniform(-1.0, 1.0, n),
    })
    frame['target_log_rv'] = np.log(0.0005 + np.abs(rng.normal(0.0, 0.0002, n)))
    frame['regime'] = 'medium'
    return frame


def test_common_validation_origins_are_identical_across_lookbacks():
    from tcc2.gate6 import build_sequence_loaders

    train = _frame('2020-01-01', 100, seed=1)
    val = _frame('2020-04-10', 80, seed=2)
    small = build_sequence_loaders(
        train, val, I1_FEATURES, lookback=7, common_max_lookback=20, batch_size=16
    )
    large = build_sequence_loaders(
        train, val, I1_FEATURES, lookback=20, common_max_lookback=20, batch_size=16
    )
    assert small.validation_origins.equals(large.validation_origins)
    assert len(small.validation_origins) == 61
    assert small.scaler_mean == pytest.approx(train[I1_FEATURES].mean().to_numpy(dtype=float))


def test_default_recurrent_grid_has_24_unique_configs_per_model():
    from tcc2.gate6 import recurrent_grid

    grid = recurrent_grid()
    assert len(grid) == 24
    assert len({row.key for row in grid}) == 24
    assert all(row.dropout == 0.0 for row in grid if row.num_layers == 1)
    assert {row.lookback for row in grid} == {7, 14, 30, 60}
    assert {row.hidden_size for row in grid} == {32, 64}


def test_tie_break_prefers_lower_complexity_after_qlike_tie():
    from tcc2.gate6 import choose_best_config

    rows = pd.DataFrame([
        {'config_key': 'large', 'validation_qlike': 0.100000000001, 'parameter_count': 1000,
         'lookback': 60, 'num_layers': 2, 'hidden_size': 64, 'dropout': 0.2, 'status': 'ok'},
        {'config_key': 'small', 'validation_qlike': 0.100000000002, 'parameter_count': 200,
         'lookback': 30, 'num_layers': 1, 'hidden_size': 32, 'dropout': 0.0, 'status': 'ok'},
    ])
    best = choose_best_config(rows, tie_tolerance=1e-8)
    assert best['config_key'] == 'small'


def test_load_tuning_corpus_verifies_hashes_and_never_requires_test_rows(tmp_path: Path):
    from tcc2.gate6 import load_tuning_corpus

    run = tmp_path / 'tuning'
    run.mkdir()
    train = _frame('2020-01-01', 70, seed=3)
    val = _frame('2020-03-11', 30, seed=4)
    train_path = run / 'train.csv'
    val_path = run / 'validation.csv'
    train.to_csv(train_path, index=False)
    val.to_csv(val_path, index=False)

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        'train_sha256': sha(train_path),
        'validation_sha256': sha(val_path),
        'sealed_test_sha256': 'a' * 64,
        'test_is_sealed': True,
    }
    (run / 'tuning_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    corpus = load_tuning_corpus(run)
    assert len(corpus.train) == 70
    assert len(corpus.validation) == 30
    assert corpus.sealed_test_sha256 == 'a' * 64
    assert not any('test.csv' == p.name.lower() for p in run.iterdir())

    train_path.write_text(train_path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='hash'):
        load_tuning_corpus(run)


def test_run_recurrent_grid_one_config_produces_validation_result(tmp_path: Path):
    from tcc2.gate6 import RecurrentConfig, TuningCorpus, run_recurrent_grid

    train = _frame('2020-01-01', 90, seed=5)
    val = _frame('2020-03-31', 50, seed=6)
    corpus = TuningCorpus(
        run_dir=tmp_path,
        train=train,
        validation=val,
        manifest={'test_is_sealed': True},
        sealed_test_sha256='b' * 64,
    )
    table = run_recurrent_grid(
        'lstm', corpus, I1_FEATURES,
        grid=[RecurrentConfig(lookback=7, hidden_size=4, num_layers=1, dropout=0.0)],
        seeds=(17,), common_max_lookback=10, batch_size=16,
        max_epochs=1, patience=1, device='cpu',
    )
    assert len(table) == 1
    row = table.iloc[0]
    assert row['status'] == 'ok'
    assert np.isfinite(row['validation_qlike'])
    assert row['parameter_count'] > 0
    assert row['validation_origins'] == 41


def test_write_selection_manifest_binds_tuning_hash_and_choices(tmp_path: Path):
    from tcc2.gate6 import TuningCorpus, write_selection_manifest

    corpus = TuningCorpus(
        run_dir=tmp_path,
        train=_frame('2020-01-01', 70, seed=7),
        validation=_frame('2020-03-11', 30, seed=8),
        manifest={
            'train_sha256': '1' * 64,
            'validation_sha256': '2' * 64,
            'test_is_sealed': True,
        },
        sealed_test_sha256='3' * 64,
    )
    selected = {
        'lstm': {'config_key': 'lb30_h32_l1_d0.0', 'lookback': 30},
        'gru': {'config_key': 'lb14_h32_l1_d0.0', 'lookback': 14},
    }
    path = write_selection_manifest(
        tmp_path / 'selection.json', corpus=corpus, selected=selected,
        gate5_sha='4' * 40, gate6_sha='5' * 40,
    )
    payload = json.loads(path.read_text(encoding='utf-8'))
    assert payload['sealed_test_sha256'] == '3' * 64
    assert payload['selected']['lstm']['lookback'] == 30
    assert payload['test_opened'] is False
