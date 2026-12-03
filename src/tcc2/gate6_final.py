from __future__ import annotations

from dataclasses import asdict, is_dataclass
from itertools import combinations
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

from .dataset import make_segmented_sequences
from .experiment import ExperimentInputs, run_candidate_model
from .information import I0_FEATURES, I1_FEATURES, I2_FEATURES
from .metrics import qlike, qlike_losses, volatility_metrics
from .statistics import diebold_mariano, holm_adjust


PRIMARY_MODELS = ("persistence", "har_rv", "garch", "egarch", "ridge", "linear_svr", "lstm", "gru")
INFO_SETS = {
    "I0_VOL": I0_FEATURES,
    "I1_MARKET": I1_FEATURES,
    "I2_MARKET_FGI": I2_FEATURES,
}


def common_test_origins(test: pd.DataFrame, selected: Mapping[str, Mapping[str, Any]]) -> pd.DatetimeIndex:
    lookbacks = [int(selected[name]["lookback"]) for name in ("lstm", "gru")]
    max_lookback = max(lookbacks)
    _, _, origins = make_segmented_sequences(test, list(I1_FEATURES), "target_log_rv", max_lookback)
    if len(origins) == 0:
        raise ValueError("sealed test has no common recurrent forecast origins")
    return origins


def _cost_payload(cost: Any) -> dict[str, Any]:
    if is_dataclass(cost):
        payload = asdict(cost)
    else:
        payload = {key: getattr(cost, key) for key in (
            "wall_seconds", "rss_peak_observed_bytes", "hardware", "platform",
            "python_version", "package_versions",
        ) if hasattr(cost, key)}
    for key, value in list(payload.items()):
        if isinstance(value, (dict, list, tuple)):
            payload[key] = json.dumps(value, sort_keys=True, default=str)
    return payload


def prediction_frame(
    result: Any,
    common_origins: pd.DatetimeIndex,
    test: pd.DataFrame,
    *,
    information_set: str,
) -> pd.DataFrame:
    result_origins = pd.DatetimeIndex(pd.to_datetime(result.origin_dates, utc=True))
    positions = {origin: i for i, origin in enumerate(result_origins)}
    missing = [origin for origin in common_origins if origin not in positions]
    if missing:
        raise ValueError(f"{result.model} is missing common origins: {missing[:3]}")
    idx = np.asarray([positions[origin] for origin in common_origins], dtype=int)
    predictions = np.asarray(result.predictions, dtype=float).reshape(-1)[idx]
    actual = np.asarray(result.actual_variance, dtype=float).reshape(-1)[idx]
    target_dates = pd.DatetimeIndex(pd.to_datetime(result.target_dates, utc=True))[idx]
    losses, _ = qlike_losses(actual, predictions)

    regime_source = test.copy()
    regime_source["date"] = pd.to_datetime(regime_source["date"], utc=True)
    if "regime" not in regime_source.columns:
        raise ValueError("sealed test requires train-threshold regime labels")
    regime_map = regime_source.set_index("date")["regime"]
    regimes = regime_map.reindex(common_origins)
    if regimes.isna().any():
        raise ValueError("regime labels are missing for common origins")

    return pd.DataFrame({
        "model": str(result.model),
        "information_set": str(information_set),
        "origin_date": common_origins,
        "target_date": target_dates,
        "regime": regimes.to_numpy(),
        "actual_variance": actual,
        "prediction": predictions,
        "qlike_loss": losses,
        "prediction_floored": predictions < 1e-12,
    })


def metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model, info), group in predictions.groupby(["model", "information_set"], sort=False):
        actual = group["actual_variance"].to_numpy(dtype=float)
        pred = group["prediction"].to_numpy(dtype=float)
        qlike_value, floor_count = qlike(actual, pred)
        secondary = volatility_metrics(actual, pred)
        rows.append({
            "model": model, "information_set": info, "n": int(len(group)),
            "qlike": float(qlike_value), "mse": float(secondary["mse"]),
            "rmse": float(secondary["rmse"]), "mae": float(secondary["mae"]),
            "qlike_floor_count": int(floor_count),
        })
    return pd.DataFrame(rows)


def regime_metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model, info, regime), group in predictions.groupby(["model", "information_set", "regime"], sort=False):
        actual = group["actual_variance"].to_numpy(dtype=float)
        pred = group["prediction"].to_numpy(dtype=float)
        qlike_value, floor_count = qlike(actual, pred)
        secondary = volatility_metrics(actual, pred)
        rows.append({
            "model": model, "information_set": info, "regime": regime, "n": int(len(group)),
            "qlike": float(qlike_value), "mse": float(secondary["mse"]),
            "rmse": float(secondary["rmse"]), "mae": float(secondary["mae"]),
            "qlike_floor_count": int(floor_count),
        })
    return pd.DataFrame(rows)


def dm_holm_table(predictions: pd.DataFrame) -> pd.DataFrame:
    models = list(dict.fromkeys(predictions["model"].astype(str).tolist()))
    if len(models) < 2:
        return pd.DataFrame(columns=["model_a", "model_b", "statistic", "p_value", "holm_p_value", "mean_loss_diff", "n", "h"])
    work = predictions.copy()
    work["origin_date"] = pd.to_datetime(work["origin_date"], utc=True)
    actual_by_origin = work.groupby("origin_date", sort=True)["actual_variance"].first()
    wide = work.pivot(index="origin_date", columns="model", values="prediction").sort_index()
    rows: list[dict[str, Any]] = []
    for model_a, model_b in combinations(models, 2):
        paired = wide[[model_a, model_b]].dropna()
        actual = actual_by_origin.reindex(paired.index).to_numpy(dtype=float)
        loss_a, _ = qlike_losses(actual, paired[model_a].to_numpy(dtype=float))
        loss_b, _ = qlike_losses(actual, paired[model_b].to_numpy(dtype=float))
        dm = diebold_mariano(loss_a, loss_b, h=1)
        rows.append({
            "model_a": model_a, "model_b": model_b,
            "statistic": float(dm["statistic"]), "p_value": float(dm["p_value"]),
            "mean_loss_diff": float(dm["mean_loss_diff"]), "n": int(dm["n"]), "h": int(dm["h"]),
        })
    table = pd.DataFrame(rows)
    table["holm_p_value"] = holm_adjust(table["p_value"].to_numpy(dtype=float))
    return table[["model_a", "model_b", "statistic", "p_value", "holm_p_value", "mean_loss_diff", "n", "h"]]


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=batch_size, shuffle=False)


def build_final_sequence_inputs(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    *,
    lookback: int,
    batch_size: int = 32,
) -> ExperimentInputs:
    scaler = StandardScaler().fit(train[feature_cols].to_numpy(dtype=float))

    def prepare(frame: pd.DataFrame):
        scaled = frame.copy()
        scaled.loc[:, feature_cols] = scaler.transform(frame[feature_cols].to_numpy(dtype=float))
        return make_segmented_sequences(scaled, feature_cols, "target_log_rv", lookback)

    train_X, train_y, _ = prepare(train)
    val_X, val_y, _ = prepare(val)
    test_X, test_y, test_origins = prepare(test)
    if min(len(train_X), len(val_X), len(test_X)) == 0:
        raise ValueError("final recurrent evaluation has an empty sequence partition")
    return ExperimentInputs(
        train=train, val=val, evaluation=test, feature_cols=list(feature_cols),
        train_loader=_loader(train_X, train_y, batch_size),
        val_loader=_loader(val_X, val_y, batch_size),
        evaluation_loader=_loader(test_X, test_y, batch_size),
        sequence_origin_dates=test_origins, input_size=len(feature_cols),
    )


def build_return_history(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    parts = []
    for frame in (train, val, test):
        part = frame[["date", "daily_log_return"]].copy()
        part["date"] = pd.to_datetime(part["date"], utc=True)
        parts.append(part)
    combined = pd.concat(parts, ignore_index=True).sort_values("date")
    if combined["date"].duplicated().any():
        raise ValueError("return history contains duplicate dates")
    values = combined["daily_log_return"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("return history contains non-finite values")
    return pd.Series(values, index=pd.DatetimeIndex(combined["date"]), name="daily_log_return")


def evaluate_prepared(
    prepared: Any,
    selected: Mapping[str, Mapping[str, Any]],
    output_dir: str | Path,
    *,
    sealed_test_sha256: str,
    selection_manifest_sha256: str,
    selection_manifest_commit: str,
    final_runner_sha: str,
    seeds: tuple[int, ...] = (17, 42, 73),
    batch_size: int = 32,
    max_epochs: int = 200,
    patience: int = 20,
    learning_rate: float = 1e-3,
    device: str = "cpu",
) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    units = out / "units"
    units.mkdir()

    train = prepared.train_regimes.copy()
    val = prepared.val_regimes.copy()
    test = prepared.test_regimes.copy()
    common = common_test_origins(test, selected)
    history = build_return_history(train, val, test)

    primary_frames: list[pd.DataFrame] = []
    ablation_frames: list[pd.DataFrame] = []
    costs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    primary_results: dict[str, Any] = {}

    def save_success(result: Any, info: str, phase: str) -> pd.DataFrame:
        frame = prediction_frame(result, common, test, information_set=info)
        frame.to_csv(units / f"{phase}__{result.model}__{info}.csv", index=False)
        row = {"phase": phase, "model": result.model, "information_set": info, **_cost_payload(result.cost)}
        row["metadata"] = json.dumps(getattr(result, "metadata", {}), sort_keys=True, default=str)
        row["warnings"] = json.dumps(getattr(result, "warnings", []), default=str)
        costs.append(row)
        return frame

    base_inputs = ExperimentInputs(
        train=train, val=val, evaluation=test, feature_cols=list(I1_FEATURES), return_history=history
    )
    for model in PRIMARY_MODELS[:6]:
        info = "I1_MARKET" if model in {"ridge", "linear_svr"} else "NATIVE"
        try:
            result = run_candidate_model(model, base_inputs)
            primary_results[model] = result
            primary_frames.append(save_success(result, info, "primary"))
        except Exception as exc:
            failures.append({"phase": "primary", "model": model, "information_set": info, "error": f"{type(exc).__name__}: {exc}"})

    for model in ("lstm", "gru"):
        config = selected[model]
        try:
            inputs = build_final_sequence_inputs(
                train, val, test, list(I1_FEATURES), lookback=int(config["lookback"]), batch_size=batch_size
            )
            result = run_candidate_model(
                model, inputs, seeds=seeds, hidden_size=int(config["hidden_size"]),
                num_layers=int(config["num_layers"]), dropout=float(config["dropout"]),
                max_epochs=max_epochs, patience=patience, learning_rate=learning_rate, device=device,
            )
            primary_results[model] = result
            frame = save_success(result, "I1_MARKET", "primary")
            primary_frames.append(frame)
            ablation_frames.append(frame.copy())
        except Exception as exc:
            failures.append({"phase": "primary", "model": model, "information_set": "I1_MARKET", "error": f"{type(exc).__name__}: {exc}"})

    for model in ("lstm", "gru"):
        config = selected[model]
        for info in ("I0_VOL", "I2_MARKET_FGI"):
            try:
                inputs = build_final_sequence_inputs(
                    train, val, test, list(INFO_SETS[info]), lookback=int(config["lookback"]), batch_size=batch_size
                )
                result = run_candidate_model(
                    model, inputs, seeds=seeds, hidden_size=int(config["hidden_size"]),
                    num_layers=int(config["num_layers"]), dropout=float(config["dropout"]),
                    max_epochs=max_epochs, patience=patience, learning_rate=learning_rate, device=device,
                )
                ablation_frames.append(save_success(result, info, "ablation"))
            except Exception as exc:
                failures.append({"phase": "ablation", "model": model, "information_set": info, "error": f"{type(exc).__name__}: {exc}"})

    if not primary_frames:
        raise RuntimeError("all primary sealed-test models failed")
    primary = pd.concat(primary_frames, ignore_index=True)
    ablation = pd.concat(ablation_frames, ignore_index=True) if ablation_frames else pd.DataFrame()
    primary_metrics = metrics_table(primary)
    regime_metrics = regime_metrics_table(primary)
    dm = dm_holm_table(primary)
    ablation_metrics = metrics_table(ablation) if not ablation.empty else pd.DataFrame()
    cost_table = pd.DataFrame(costs)
    failure_table = pd.DataFrame(failures, columns=["phase", "model", "information_set", "error"])

    primary.to_csv(out / "primary_predictions.csv", index=False)
    primary_metrics.to_csv(out / "primary_metrics.csv", index=False)
    regime_metrics.to_csv(out / "regime_metrics.csv", index=False)
    dm.to_csv(out / "dm_holm.csv", index=False)
    ablation.to_csv(out / "ablation_predictions.csv", index=False)
    ablation_metrics.to_csv(out / "ablation_metrics.csv", index=False)
    cost_table.to_csv(out / "costs.csv", index=False)
    failure_table.to_csv(out / "failures.csv", index=False)

    summary = {
        "status": "complete",
        "sealed_test_sha256": sealed_test_sha256,
        "selection_manifest_sha256": selection_manifest_sha256,
        "selection_manifest_commit": selection_manifest_commit,
        "final_runner_sha": final_runner_sha,
        "common_origin_count": int(len(common)),
        "common_origin_min": common.min().isoformat(),
        "common_origin_max": common.max().isoformat(),
        "successful_primary_models": primary_metrics["model"].tolist(),
        "primary_failure_count": int((failure_table["phase"] == "primary").sum()) if not failure_table.empty else 0,
        "ablation_failure_count": int((failure_table["phase"] == "ablation").sum()) if not failure_table.empty else 0,
        "dm_comparison_count": int(len(dm)),
        "no_post_test_retuning": True,
    }
    with (out / "FINAL_EVALUATION_COMPLETE.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return summary
