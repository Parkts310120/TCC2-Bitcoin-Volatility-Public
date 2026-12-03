from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from .baselines import (
    ForecastResult,
    forecast_garch,
    forecast_har_rv,
    forecast_persistence,
    forecast_tabular,
)
from .cost import CostRecord, measure_process_cost
from .metrics import qlike, volatility_metrics
from .training import EnsembleForecast, run_seed_ensemble


@dataclass
class ExperimentInputs:
    train: pd.DataFrame
    val: pd.DataFrame
    evaluation: pd.DataFrame
    feature_cols: list[str]
    return_history: pd.Series | None = None
    train_loader: DataLoader | None = None
    val_loader: DataLoader | None = None
    evaluation_loader: DataLoader | None = None
    sequence_origin_dates: pd.DatetimeIndex | None = None
    input_size: int | None = None


@dataclass
class UnifiedForecast:
    model: str
    origin_dates: pd.DatetimeIndex
    target_dates: pd.DatetimeIndex
    predictions: np.ndarray
    actual_variance: np.ndarray
    metrics: dict[str, float]
    qlike_floor_count: int
    cost: CostRecord
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _evaluation_rows(
    evaluation: pd.DataFrame,
    origin_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    frame = evaluation.copy()
    frame['date'] = pd.to_datetime(frame['date'], utc=True)
    if frame['date'].duplicated().any():
        raise ValueError('evaluation dates must be unique')
    indexed = frame.set_index('date')
    origins = pd.DatetimeIndex(pd.to_datetime(origin_dates, utc=True))
    missing = origins.difference(indexed.index)
    if len(missing):
        raise ValueError(f'evaluation is missing forecast origins: {list(missing)}')
    return indexed.loc[origins].reset_index()


def _actual_from_rows(rows: pd.DataFrame) -> np.ndarray:
    if 'target_log_rv' not in rows.columns:
        raise ValueError('evaluation rows require target_log_rv')
    actual = np.exp(pd.to_numeric(rows['target_log_rv'], errors='raise').to_numpy(dtype=float))
    if not np.isfinite(actual).all() or (actual <= 0).any():
        raise ValueError('evaluation target variance must be finite and positive')
    return actual


def _wrap_baseline(result: ForecastResult, evaluation: pd.DataFrame, cost: CostRecord) -> UnifiedForecast:
    rows = _evaluation_rows(evaluation, result.origin_dates)
    actual = result.actual_variance if result.actual_variance is not None else _actual_from_rows(rows)
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predictions = np.asarray(result.predictions, dtype=float).reshape(-1)
    if len(actual) != len(predictions):
        raise ValueError('baseline prediction/actual alignment mismatch')
    qlike_value, floor_count = qlike(actual, predictions)
    secondary = volatility_metrics(actual, predictions)
    metrics = {'qlike': qlike_value, **secondary}
    metadata = dict(result.metadata)
    metadata.update({
        'fit_seconds': float(result.fit_seconds),
        'inference_seconds': float(result.inference_seconds),
    })
    return UnifiedForecast(
        model=result.model,
        origin_dates=result.origin_dates,
        target_dates=result.target_dates,
        predictions=predictions,
        actual_variance=actual,
        metrics=metrics,
        qlike_floor_count=floor_count,
        cost=cost,
        metadata=metadata,
        warnings=list(result.warnings),
    )


def run_candidate_model(
    model: str,
    inputs: ExperimentInputs,
    *,
    seeds: tuple[int, ...] = (17, 42, 73),
    hidden_size: int = 32,
    num_layers: int = 1,
    dropout: float = 0.0,
    max_epochs: int = 200,
    patience: int = 20,
    learning_rate: float = 1e-3,
    device: str = 'cpu',
) -> UnifiedForecast:
    name = model.lower()
    if name == 'persistence':
        result, cost = measure_process_cost(forecast_persistence, inputs.train, inputs.val, inputs.evaluation)
        return _wrap_baseline(result, inputs.evaluation, cost)
    if name == 'har_rv':
        result, cost = measure_process_cost(forecast_har_rv, inputs.train, inputs.val, inputs.evaluation)
        return _wrap_baseline(result, inputs.evaluation, cost)
    if name in {'ridge', 'linear_svr'}:
        result, cost = measure_process_cost(
            forecast_tabular,
            inputs.train,
            inputs.val,
            inputs.evaluation,
            inputs.feature_cols,
            name,
        )
        return _wrap_baseline(result, inputs.evaluation, cost)
    if name in {'garch', 'egarch'}:
        if inputs.return_history is None:
            raise ValueError(f'{name} requires return_history')
        origins = pd.DatetimeIndex(pd.to_datetime(inputs.evaluation['date'], utc=True))
        result, cost = measure_process_cost(forecast_garch, inputs.return_history, origins, name)
        return _wrap_baseline(result, inputs.evaluation, cost)
    if name in {'lstm', 'gru'}:
        if inputs.train_loader is None or inputs.val_loader is None or inputs.evaluation_loader is None:
            raise ValueError(f'{name} requires train/validation/evaluation loaders')
        if inputs.input_size is None:
            raise ValueError(f'{name} requires input_size')
        if inputs.sequence_origin_dates is None:
            raise ValueError(f'{name} requires sequence_origin_dates')
        ensemble, cost = measure_process_cost(
            run_seed_ensemble,
            model_type=name,
            input_size=inputs.input_size,
            train_loader=inputs.train_loader,
            val_loader=inputs.val_loader,
            test_loader=inputs.evaluation_loader,
            seeds=seeds,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            max_epochs=max_epochs,
            patience=patience,
            learning_rate=learning_rate,
            device=device,
        )
        assert isinstance(ensemble, EnsembleForecast)
        origins = pd.DatetimeIndex(pd.to_datetime(inputs.sequence_origin_dates, utc=True))
        rows = _evaluation_rows(inputs.evaluation, origins)
        actual = _actual_from_rows(rows)
        predictions = np.asarray(ensemble.ensemble_predictions, dtype=float).reshape(-1)
        if len(predictions) != len(origins) or len(actual) != len(predictions):
            raise ValueError('neural prediction/origin/actual alignment mismatch')
        qlike_value, floor_count = qlike(actual, predictions)
        metrics = {'qlike': qlike_value, **volatility_metrics(actual, predictions)}
        return UnifiedForecast(
            model=name,
            origin_dates=origins,
            target_dates=pd.DatetimeIndex(pd.to_datetime(rows['target_date'], utc=True)),
            predictions=predictions,
            actual_variance=actual,
            metrics=metrics,
            qlike_floor_count=floor_count,
            cost=cost,
            metadata={
                'seeds': list(ensemble.seeds),
                'seed_val_qlike': ensemble.seed_val_qlike,
                'parameter_count': int(ensemble.parameter_count),
                'training_seconds': float(ensemble.training_seconds),
                'inference_seconds': float(ensemble.inference_seconds),
                'hidden_size': int(hidden_size),
                'num_layers': int(num_layers),
                'dropout': float(dropout),
            },
        )
    raise ValueError(f'unknown candidate model: {model}')
