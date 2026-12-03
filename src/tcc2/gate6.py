from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .dataset import make_segmented_sequences
from .integrity import sha256_file


@dataclass(frozen=True)
class RecurrentConfig:
    lookback: int
    hidden_size: int
    num_layers: int
    dropout: float

    @property
    def key(self) -> str:
        return (
            f"lb{self.lookback}_h{self.hidden_size}_"
            f"l{self.num_layers}_d{self.dropout:.1f}"
        )


@dataclass
class SequenceLoaders:
    train_loader: DataLoader
    validation_loader: DataLoader
    validation_origins: pd.DatetimeIndex
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    input_size: int


@dataclass
class TuningCorpus:
    run_dir: Path
    train: pd.DataFrame
    validation: pd.DataFrame
    manifest: dict
    sealed_test_sha256: str


def recurrent_grid(
    lookbacks: tuple[int, ...] = (7, 14, 30, 60),
    hidden_sizes: tuple[int, ...] = (32, 64),
    recurrent_layers: tuple[int, ...] = (1, 2),
    dropout_values: tuple[float, ...] = (0.0, 0.2),
) -> list[RecurrentConfig]:
    grid: list[RecurrentConfig] = []
    for lookback in lookbacks:
        for hidden_size in hidden_sizes:
            for num_layers in recurrent_layers:
                allowed_dropouts = (0.0,) if num_layers == 1 else dropout_values
                for dropout in allowed_dropouts:
                    grid.append(
                        RecurrentConfig(
                            lookback=int(lookback),
                            hidden_size=int(hidden_size),
                            num_layers=int(num_layers),
                            dropout=float(dropout),
                        )
                    )
    return grid


def _load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in ("date", "target_date"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def load_tuning_corpus(run_dir: str | Path) -> TuningCorpus:
    root = Path(run_dir)
    manifest_path = root / "tuning_manifest.json"
    train_path = root / "train.csv"
    validation_path = root / "validation.csv"
    for path in (manifest_path, train_path, validation_path):
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_is_sealed") is not True:
        raise ValueError("tuning manifest does not confirm sealed test")
    if sha256_file(train_path) != manifest.get("train_sha256"):
        raise ValueError("train hash mismatch")
    if sha256_file(validation_path) != manifest.get("validation_sha256"):
        raise ValueError("validation hash mismatch")
    sealed_hash = str(manifest.get("sealed_test_sha256", ""))
    if len(sealed_hash) != 64:
        raise ValueError("sealed test hash commitment is invalid")
    return TuningCorpus(
        run_dir=root,
        train=_load_frame(train_path),
        validation=_load_frame(validation_path),
        manifest=manifest,
        sealed_test_sha256=sealed_hash,
    )


def _scaled_frame(
    frame: pd.DataFrame,
    feature_cols: list[str],
    scaler: StandardScaler,
) -> pd.DataFrame:
    out = frame.copy()
    out.loc[:, feature_cols] = scaler.transform(out[feature_cols].to_numpy(dtype=float))
    return out


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def build_sequence_loaders(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_cols: list[str],
    *,
    lookback: int,
    common_max_lookback: int = 60,
    batch_size: int = 32,
) -> SequenceLoaders:
    if lookback < 1 or common_max_lookback < lookback:
        raise ValueError("common_max_lookback must be >= lookback >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    missing_train = sorted(set(feature_cols).difference(train.columns))
    missing_val = sorted(set(feature_cols).difference(validation.columns))
    if missing_train or missing_val:
        raise ValueError(f"missing features train={missing_train} validation={missing_val}")

    train_values = train[feature_cols].to_numpy(dtype=float)
    val_values = validation[feature_cols].to_numpy(dtype=float)
    if not np.isfinite(train_values).all() or not np.isfinite(val_values).all():
        raise ValueError("Gate 6 features must be finite")
    scaler = StandardScaler().fit(train_values)
    train_scaled = _scaled_frame(train, feature_cols, scaler)
    val_scaled = _scaled_frame(validation, feature_cols, scaler)

    train_X, train_y, _ = make_segmented_sequences(
        train_scaled, feature_cols, "target_log_rv", lookback
    )
    val_X, val_y, val_origins = make_segmented_sequences(
        val_scaled, feature_cols, "target_log_rv", lookback
    )
    _, _, common_origins = make_segmented_sequences(
        val_scaled, feature_cols, "target_log_rv", common_max_lookback
    )
    common_set = set(common_origins)
    keep = np.asarray([origin in common_set for origin in val_origins], dtype=bool)
    val_X = val_X[keep]
    val_y = val_y[keep]
    filtered_origins = val_origins[keep]
    if len(train_X) == 0 or len(val_X) == 0:
        raise ValueError("insufficient sequences for Gate 6 tuning")
    if not filtered_origins.equals(common_origins):
        raise RuntimeError("validation origin alignment failed")

    return SequenceLoaders(
        train_loader=_loader(train_X, train_y, batch_size),
        validation_loader=_loader(val_X, val_y, batch_size),
        validation_origins=filtered_origins,
        scaler_mean=scaler.mean_.astype(float),
        scaler_scale=scaler.scale_.astype(float),
        input_size=len(feature_cols),
    )


def choose_best_config(
    rows: pd.DataFrame,
    *,
    tie_tolerance: float = 1e-8,
) -> dict:
    if tie_tolerance < 0:
        raise ValueError("tie_tolerance must be non-negative")
    required = {
        "config_key", "validation_qlike", "parameter_count", "lookback",
        "num_layers", "hidden_size", "dropout", "status",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"selection table missing columns: {', '.join(missing)}")
    successful = rows.loc[rows["status"] == "ok"].copy()
    if successful.empty:
        raise RuntimeError("no successful recurrent configuration")
    successful["validation_qlike"] = pd.to_numeric(successful["validation_qlike"], errors="raise")
    minimum = float(successful["validation_qlike"].min())
    tied = successful.loc[successful["validation_qlike"] <= minimum + tie_tolerance].copy()
    tied = tied.sort_values(
        ["parameter_count", "lookback", "num_layers", "hidden_size", "dropout", "config_key"],
        kind="mergesort",
    )
    return tied.iloc[0].to_dict()


def _loader_target_variance(loader: DataLoader) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for _, batch_y in loader:
        chunks.append(batch_y.detach().cpu().numpy().reshape(-1))
    if not chunks:
        return np.empty(0, dtype=float)
    return np.exp(np.concatenate(chunks).astype(float))


def run_recurrent_grid(
    model_type: str,
    corpus: TuningCorpus,
    feature_cols: list[str],
    *,
    grid: list[RecurrentConfig] | None = None,
    seeds: tuple[int, ...] = (17, 42, 73),
    common_max_lookback: int = 60,
    batch_size: int = 32,
    max_epochs: int = 200,
    patience: int = 20,
    learning_rate: float = 1e-3,
    device: str = "cpu",
) -> pd.DataFrame:
    from .metrics import qlike
    from .training import run_seed_ensemble

    name = model_type.lower()
    if name not in {"lstm", "gru"}:
        raise ValueError("model_type must be lstm or gru")
    configs = list(grid) if grid is not None else recurrent_grid()
    if not configs:
        raise ValueError("recurrent grid must not be empty")

    rows: list[dict] = []
    for config in configs:
        row = {
            "model": name,
            "config_key": config.key,
            "lookback": config.lookback,
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "status": "error",
            "error": "",
        }
        try:
            loaders = build_sequence_loaders(
                corpus.train,
                corpus.validation,
                feature_cols,
                lookback=config.lookback,
                common_max_lookback=common_max_lookback,
                batch_size=batch_size,
            )
            ensemble = run_seed_ensemble(
                model_type=name,
                input_size=loaders.input_size,
                train_loader=loaders.train_loader,
                val_loader=loaders.validation_loader,
                test_loader=loaders.validation_loader,
                seeds=seeds,
                hidden_size=config.hidden_size,
                num_layers=config.num_layers,
                dropout=config.dropout,
                max_epochs=max_epochs,
                patience=patience,
                learning_rate=learning_rate,
                device=device,
            )
            actual = _loader_target_variance(loaders.validation_loader)
            predictions = np.asarray(ensemble.ensemble_predictions, dtype=float).reshape(-1)
            if len(actual) != len(predictions):
                raise RuntimeError("validation prediction/target length mismatch")
            validation_qlike, floor_count = qlike(actual, predictions)
            row.update({
                "status": "ok",
                "validation_qlike": float(validation_qlike),
                "qlike_floor_count": int(floor_count),
                "parameter_count": int(ensemble.parameter_count),
                "training_seconds": float(ensemble.training_seconds),
                "inference_seconds": float(ensemble.inference_seconds),
                "validation_origins": int(len(loaders.validation_origins)),
                "seed_val_qlike": json.dumps(
                    {str(k): float(v) for k, v in ensemble.seed_val_qlike.items()},
                    sort_keys=True,
                ),
            })
        except Exception as exc:  # retain technical failures as experimental evidence
            row.update({
                "validation_qlike": np.nan,
                "qlike_floor_count": np.nan,
                "parameter_count": np.nan,
                "training_seconds": np.nan,
                "inference_seconds": np.nan,
                "validation_origins": 0,
                "seed_val_qlike": "{}",
                "error": f"{type(exc).__name__}: {exc}",
            })
        rows.append(row)
    return pd.DataFrame(rows)


def write_selection_manifest(
    path: str | Path,
    *,
    corpus: TuningCorpus,
    selected: dict,
    gate5_sha: str,
    gate6_sha: str,
    extra: dict | None = None,
) -> Path:
    from datetime import datetime, timezone

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gate5_sha": str(gate5_sha),
        "gate6_sha": str(gate6_sha),
        "train_sha256": corpus.manifest.get("train_sha256"),
        "validation_sha256": corpus.manifest.get("validation_sha256"),
        "sealed_test_sha256": corpus.sealed_test_sha256,
        "test_opened": False,
        "selection_metric": "validation_qlike",
        "tie_tolerance": 1e-8,
        "selected": selected,
    }
    if extra:
        payload["extra"] = extra
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return output
