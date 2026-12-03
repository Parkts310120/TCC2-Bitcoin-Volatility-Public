from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .experiment import ExperimentInputs, run_candidate_model
from .gate6 import RecurrentConfig, TuningCorpus, run_recurrent_grid
from .information import I0_FEATURES, I1_FEATURES, I2_FEATURES


INFORMATION_SETS: dict[str, list[str]] = {
    "I0_VOL": I0_FEATURES,
    "I1_MARKET": I1_FEATURES,
    "I2_MARKET_FGI": I2_FEATURES,
}


def build_validation_return_history(corpus: TuningCorpus) -> pd.Series:
    frames = []
    for name, frame in (("train", corpus.train), ("validation", corpus.validation)):
        missing = sorted({"date", "daily_log_return"}.difference(frame.columns))
        if missing:
            raise ValueError(f"{name} data missing return-history columns: {', '.join(missing)}")
        part = frame[["date", "daily_log_return"]].copy()
        part["date"] = pd.to_datetime(part["date"], utc=True)
        part["daily_log_return"] = pd.to_numeric(part["daily_log_return"], errors="raise")
        frames.append(part)
    combined = pd.concat(frames, ignore_index=True).sort_values("date")
    if combined["date"].duplicated().any():
        raise ValueError("return history contains duplicate dates")
    values = combined["daily_log_return"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("return history must be finite")
    return pd.Series(values, index=pd.DatetimeIndex(combined["date"]), name="daily_log_return")


def _cost_payload(cost: Any) -> dict[str, Any]:
    if is_dataclass(cost):
        payload = asdict(cost)
    else:
        payload = {
            key: getattr(cost, key)
            for key in (
                "wall_seconds", "rss_peak_observed_bytes", "hardware", "platform",
                "python_version", "package_versions",
            )
            if hasattr(cost, key)
        }
    return payload


def run_econometric_validation(
    corpus: TuningCorpus,
    *,
    models: tuple[str, ...] = ("garch", "egarch"),
) -> pd.DataFrame:
    history = build_validation_return_history(corpus)
    inputs = ExperimentInputs(
        train=corpus.train,
        val=corpus.validation,
        evaluation=corpus.validation,
        feature_cols=list(I1_FEATURES),
        return_history=history,
    )
    rows: list[dict[str, Any]] = []
    for model in models:
        if model not in {"garch", "egarch"}:
            raise ValueError("econometric validation model must be garch or egarch")
        row: dict[str, Any] = {"model": model, "status": "error", "error": ""}
        try:
            result = run_candidate_model(model, inputs)
            row.update({
                "status": "ok",
                "validation_qlike": float(result.metrics["qlike"]),
                "validation_mse": float(result.metrics["mse"]),
                "validation_rmse": float(result.metrics["rmse"]),
                "validation_mae": float(result.metrics["mae"]),
                "qlike_floor_count": int(result.qlike_floor_count),
                "validation_origins": int(len(result.origin_dates)),
                "metadata": result.metadata,
                "warnings": list(result.warnings),
                "cost": _cost_payload(result.cost),
            })
        except Exception as exc:  # failures are retained as experimental evidence
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def _selected_config(selected: Mapping[str, Any]) -> RecurrentConfig:
    required = ("lookback", "hidden_size", "num_layers", "dropout")
    missing = [key for key in required if key not in selected]
    if missing:
        raise ValueError(f"selected recurrent configuration missing: {', '.join(missing)}")
    return RecurrentConfig(
        lookback=int(selected["lookback"]),
        hidden_size=int(selected["hidden_size"]),
        num_layers=int(selected["num_layers"]),
        dropout=float(selected["dropout"]),
    )


def run_information_ablation(
    corpus: TuningCorpus,
    selected: Mapping[str, Mapping[str, Any]],
    *,
    models: tuple[str, ...] = ("lstm", "gru"),
    information_sets: tuple[str, ...] = ("I0_VOL", "I1_MARKET", "I2_MARKET_FGI"),
    seeds: tuple[int, ...] = (17, 42, 73),
    common_max_lookback: int = 60,
    batch_size: int = 32,
    max_epochs: int = 200,
    patience: int = 20,
    learning_rate: float = 1e-3,
    device: str = "cpu",
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for model in models:
        if model not in {"lstm", "gru"}:
            raise ValueError("ablation model must be lstm or gru")
        if model not in selected:
            raise ValueError(f"missing selected architecture for {model}")
        config = _selected_config(selected[model])
        for information_set in information_sets:
            if information_set not in INFORMATION_SETS:
                raise ValueError(f"unknown information set: {information_set}")
            features = INFORMATION_SETS[information_set]
            result = run_recurrent_grid(
                model,
                corpus,
                list(features),
                grid=[config],
                seeds=seeds,
                common_max_lookback=common_max_lookback,
                batch_size=batch_size,
                max_epochs=max_epochs,
                patience=patience,
                learning_rate=learning_rate,
                device=device,
            ).copy()
            result.insert(1, "information_set", information_set)
            result["architecture_frozen_from"] = "I1_MARKET_validation_selection"
            rows.append(result)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_capacity_experiment(
    corpus: TuningCorpus,
    *,
    hidden_sizes: tuple[int, ...] = (16, 32, 64, 128),
    seeds: tuple[int, ...] = (17, 42, 73),
    lookback: int = 30,
    common_max_lookback: int = 60,
    batch_size: int = 32,
    max_epochs: int = 200,
    patience: int = 20,
    learning_rate: float = 1e-3,
    device: str = "cpu",
) -> pd.DataFrame:
    grid = [
        RecurrentConfig(lookback=int(lookback), hidden_size=int(hidden), num_layers=1, dropout=0.0)
        for hidden in hidden_sizes
    ]
    result = run_recurrent_grid(
        "lstm",
        corpus,
        list(I1_FEATURES),
        grid=grid,
        seeds=seeds,
        common_max_lookback=common_max_lookback,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        learning_rate=learning_rate,
        device=device,
    ).copy()
    result.insert(1, "information_set", "I1_MARKET")
    result["experiment"] = "capacity"
    return result



def completed_keys(path: str | Path, *, key_cols: tuple[str, ...]) -> set[tuple[Any, ...]]:
    checkpoint = Path(path)
    if not checkpoint.exists():
        return set()
    table = pd.read_csv(checkpoint)
    missing = [column for column in key_cols if column not in table.columns]
    if missing:
        raise ValueError(f"checkpoint missing key columns: {', '.join(missing)}")
    return {tuple(row) for row in table.loc[:, list(key_cols)].itertuples(index=False, name=None)}


def checkpoint_csv(
    path: str | Path,
    rows: pd.DataFrame,
    *,
    key_cols: tuple[str, ...],
) -> pd.DataFrame:
    checkpoint = Path(path)
    missing_new = [column for column in key_cols if column not in rows.columns]
    if missing_new:
        raise ValueError(f"new checkpoint rows missing key columns: {', '.join(missing_new)}")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        existing = pd.read_csv(checkpoint)
        missing_existing = [column for column in key_cols if column not in existing.columns]
        if missing_existing:
            raise ValueError(f"checkpoint missing key columns: {', '.join(missing_existing)}")
        combined = pd.concat([existing, rows], ignore_index=True)
        combined = combined.drop_duplicates(list(key_cols), keep="first")
    else:
        combined = rows.copy()
    tmp = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    combined.to_csv(tmp, index=False)
    tmp.replace(checkpoint)
    return combined

def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def build_selection_manifest_payload(
    *,
    corpus: TuningCorpus,
    selected: Mapping[str, Mapping[str, Any]],
    gate5_sha: str,
    gate6_sha: str,
    validation_tables: Mapping[str, pd.DataFrame],
    artifact_hashes: Mapping[str, str],
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    tables = {
        name: _json_safe(frame.to_dict(orient="records"))
        for name, frame in validation_tables.items()
    }
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gate5_sha": str(gate5_sha),
        "gate6_sha": str(gate6_sha),
        "train_sha256": corpus.manifest.get("train_sha256"),
        "validation_sha256": corpus.manifest.get("validation_sha256"),
        "raw_archive_hashes": _json_safe(corpus.manifest.get("raw_archives", {})),
        "sealed_test_sha256": corpus.sealed_test_sha256,
        "test_opened": False,
        "selection_metric": "validation_qlike",
        "tie_tolerance": 1e-8,
        "tie_break_rule": [
            "fewer_trainable_parameters", "shorter_lookback", "fewer_recurrent_layers",
            "smaller_hidden_size", "lower_dropout", "lexical_config_key",
        ],
        "primary_information_set": "I1_MARKET",
        "ablation_information_sets": ["I0_VOL", "I1_MARKET", "I2_MARKET_FGI"],
        "common_validation_max_lookback": 60,
        "selected": _json_safe(dict(selected)),
        "capacity_experiment": {
            "model": "lstm",
            "information_set": "I1_MARKET",
            "lookback": 30,
            "num_layers": 1,
            "hidden_sizes": [16, 32, 64, 128],
            "seeds": [17, 42, 73],
        },
        "failure_retention_policy": "technical and convergence failures remain in validation tables",
        "validation_tables": tables,
        "artifact_hashes": _json_safe(dict(artifact_hashes)),
        "environment": _json_safe(dict(environment)),
    }


def write_selection_manifest_immutable(path: str | Path, payload: Mapping[str, Any]) -> Path:
    import json

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(_json_safe(dict(payload)), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return output

