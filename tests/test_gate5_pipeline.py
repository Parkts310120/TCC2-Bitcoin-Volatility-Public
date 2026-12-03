from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tcc2.gate5_pipeline as gate5
from tcc2.gate5_pipeline import Gate5Config, run_gate5_experiment, run_gate5_smoke


def _intraday_fixture(days: int = 36) -> pd.DataFrame:
    start = pd.Timestamp('2023-12-31 23:55:00', tz='UTC')
    periods = days * 288 + 1
    times = pd.date_range(start, periods=periods, freq='5min')
    increments = 0.00015 * np.sin(np.arange(periods) / 17.0) + 0.00003
    close = 30000.0 * np.exp(np.cumsum(increments))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.0005
    low = np.minimum(open_, close) * 0.9995
    return pd.DataFrame({
        'open_time': times,
        'open': open_,
        'high': high,
        'low': low,
        'close': close,
        'volume': np.full(periods, 100.0),
        'close_time': times + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1),
    })


def _fgi_fixture() -> pd.DataFrame:
    dates = pd.date_range('2024-01-01', periods=40, freq='D', tz='UTC')
    return pd.DataFrame({
        'date': dates,
        'fear_greed_value': np.linspace(30, 70, len(dates)),
        'sentiment_score': np.linspace(-0.4, 0.4, len(dates)),
    })


def _patch_sources(monkeypatch, tmp_path: Path):
    archive = tmp_path / 'BTCUSDT-5m-2024-01.zip'
    archive.write_bytes(b'official-fixture-placeholder')
    monkeypatch.setattr(gate5, 'download_binance_5m_archives', lambda **kwargs: [archive])
    monkeypatch.setattr(gate5, 'load_binance_5m_archives', lambda paths: _intraday_fixture())
    monkeypatch.setattr(gate5, 'fetch_fear_greed', lambda: _fgi_fixture())


def test_gate5_config_defaults_match_frozen_protocol(tmp_path: Path):
    config = Gate5Config(output_dir=tmp_path / 'out', cache_dir=tmp_path / 'cache')
    assert config.symbol == 'BTCUSDT'
    assert config.interval == '5m'
    assert config.start_date == '2020-01-01'
    assert config.end_date == '2026-09-30'
    assert config.warmup_start == '2019-11-01'
    assert config.train_ratio == 0.70
    assert config.val_ratio == 0.15
    assert config.lookbacks == (7, 14, 30, 60)
    assert config.seeds == (17, 42, 73)
    assert config.primary_metric == 'qlike'
    assert config.neural_hidden_sizes == (32, 64)
    assert config.recurrent_layers == (1, 2)
    assert config.dropout_values == (0.0, 0.2)
    assert config.learning_rate == 1e-3
    assert config.batch_size == 32
    assert config.max_epochs == 200
    assert config.patience == 20
    assert config.capacity_hidden_sizes == (16, 32, 64, 128)
    assert config.capacity_lookback == 30
    assert config.capacity_layers == 1


def test_run_gate5_experiment_refuses_to_open_sealed_test_by_default(tmp_path: Path):
    config = Gate5Config(output_dir=tmp_path / 'out', cache_dir=tmp_path / 'cache')
    with pytest.raises(PermissionError, match='sealed test'):
        run_gate5_experiment(config)
    assert not list((tmp_path / 'out').glob('**/SEALED_TEST_OPENED.json'))


def test_run_gate5_smoke_writes_traceable_non_synthetic_artifacts(monkeypatch, tmp_path: Path):
    _patch_sources(monkeypatch, tmp_path)
    config = Gate5Config(
        start_date='2024-01-01',
        end_date='2024-02-04',
        warmup_start='2023-12-31',
        output_dir=tmp_path / 'out',
        cache_dir=tmp_path / 'cache',
    )
    run_dir = run_gate5_smoke(config)
    required = {
        'config.json',
        'environment.json',
        'hashes.json',
        'quality_report.csv',
        'daily_realized_variance.csv',
        'modeling_dataset.csv',
        'split_manifest.json',
        'regime_thresholds.json',
        'SMOKE_ONLY.txt',
    }
    assert required.issubset({path.name for path in run_dir.iterdir()})
    assert not (run_dir / 'SYNTHETIC_DATA_ONLY.txt').exists()
    hashes = json.loads((run_dir / 'hashes.json').read_text(encoding='utf-8'))
    assert {'raw_archives', 'normalized_5m', 'daily_rv', 'modeling_dataset', 'split_manifest'} <= hashes.keys()
    split = json.loads((run_dir / 'split_manifest.json').read_text(encoding='utf-8'))
    assert split['train']['max_date'] < split['val']['min_date'] < split['test']['min_date']


def test_opening_sealed_test_writes_immutable_audit_marker(monkeypatch, tmp_path: Path):
    _patch_sources(monkeypatch, tmp_path)
    config = Gate5Config(
        start_date='2024-01-01',
        end_date='2024-02-04',
        warmup_start='2023-12-31',
        output_dir=tmp_path / 'out',
        cache_dir=tmp_path / 'cache',
    )
    results = run_gate5_experiment(config, open_sealed_test=True)
    marker_path = results.run_dir / 'SEALED_TEST_OPENED.json'
    assert marker_path.exists()
    marker = json.loads(marker_path.read_text(encoding='utf-8'))
    assert marker['sealed_test_opened'] is True
    assert marker['commit_sha']
    assert len(marker['config_sha256']) == 64
    assert len(marker['sealed_test_sha256']) == 64
    assert results.status == 'opened_for_gate6_evaluation'


def test_tuning_prep_persists_only_train_validation_and_sealed_test_commitment(monkeypatch, tmp_path: Path):
    _patch_sources(monkeypatch, tmp_path)
    config = Gate5Config(
        start_date='2024-01-01',
        end_date='2024-02-04',
        warmup_start='2023-12-31',
        output_dir=tmp_path / 'out',
        cache_dir=tmp_path / 'cache',
    )
    run_dir = gate5.run_gate5_tuning_prep(config)
    names = {path.name for path in run_dir.iterdir()}
    assert {'train.csv', 'validation.csv', 'tuning_manifest.json', 'TUNING_INPUTS_READY.txt'} <= names
    assert 'test.csv' not in names
    assert 'modeling_dataset.csv' not in names
    assert 'SEALED_TEST_OPENED.json' not in names

    manifest = json.loads((run_dir / 'tuning_manifest.json').read_text(encoding='utf-8'))
    assert manifest['test_is_sealed'] is True
    assert len(manifest['sealed_test_sha256']) == 64
    assert manifest['train']['rows'] > 0
    assert manifest['validation']['rows'] > 0
    assert manifest['sealed_test']['rows'] > 0
