from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from tcc2.experiment import ExperimentInputs, run_candidate_model


def _frame(n: int = 300) -> pd.DataFrame:
    dates = pd.date_range('2023-01-01', periods=n, freq='D', tz='UTC')
    rv = 0.0015 + 0.0004 * (1.0 + np.sin(np.arange(n) / 13.0))
    frame = pd.DataFrame({
        'date': dates,
        'target_date': dates + pd.Timedelta(days=1),
        'realized_variance': rv,
        'rv_mean_7': pd.Series(rv).rolling(7, min_periods=1).mean(),
        'rv_mean_30': pd.Series(rv).rolling(30, min_periods=1).mean(),
        'f1': np.linspace(-1.0, 1.0, n),
        'f2': np.cos(np.arange(n) / 9.0),
    })
    next_rv = np.roll(rv, -1)
    next_rv[-1] = rv[-1]
    frame['target_log_rv'] = np.log(next_rv)
    return frame


def _loader(n: int, seed: int) -> DataLoader:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4, 2)).astype(np.float32)
    variance = 0.001 + 0.0002 * (1.0 + x[:, -1, 0]) ** 2
    y = np.log(variance).astype(np.float32).reshape(-1, 1)
    return DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=8,
        shuffle=False,
    )


def test_common_experiment_interface_executes_all_eight_candidate_families():
    frame = _frame()
    train = frame.iloc[:220].copy()
    val = frame.iloc[220:260].copy()
    evaluation = frame.iloc[260:263].copy()
    rng = np.random.default_rng(123)
    return_history = pd.Series(
        rng.normal(0.0, 0.015, size=len(frame)),
        index=pd.DatetimeIndex(frame['date']),
    )

    common = ExperimentInputs(
        train=train,
        val=val,
        evaluation=evaluation,
        feature_cols=['f1', 'f2'],
        return_history=return_history,
    )
    for name in ('persistence', 'har_rv', 'garch', 'egarch', 'ridge', 'linear_svr'):
        result = run_candidate_model(name, common)
        assert result.model == name
        assert len(result.predictions) == len(evaluation)
        assert (result.predictions > 0).all()
        assert np.isfinite(result.metrics['qlike'])
        assert result.cost.wall_seconds >= 0.0
        assert result.cost.hardware

    neural_evaluation = frame.iloc[260:272].copy()
    neural = ExperimentInputs(
        train=train,
        val=val,
        evaluation=neural_evaluation,
        feature_cols=['f1', 'f2'],
        train_loader=_loader(24, 1),
        val_loader=_loader(16, 2),
        evaluation_loader=_loader(12, 3),
        sequence_origin_dates=pd.DatetimeIndex(neural_evaluation['date']),
        input_size=2,
    )
    for name in ('lstm', 'gru'):
        result = run_candidate_model(
            name,
            neural,
            seeds=(17,),
            hidden_size=4,
            max_epochs=1,
            patience=1,
            device='cpu',
        )
        assert result.model == name
        assert len(result.predictions) == 12
        assert (result.predictions > 0).all()
        assert np.isfinite(result.metrics['qlike'])
        assert result.metadata['parameter_count'] > 0
        assert result.cost.package_versions['torch']
