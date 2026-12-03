from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .dataset import chronological_split, make_sequences, prepare_scaled_splits
from .features import build_market_features
from .integrity import sha256_file
from .metrics import regression_metrics
from .models import SequenceRegressor
from .sources import fetch_binance_daily, fetch_fear_greed, generate_synthetic_daily
from .training import predict_model, set_seed, train_model

MARKET_FEATURES = [
    "log_return",
    "range_pct",
    "volume_log_change",
    "ma7_gap",
    "ma30_gap",
    "realized_vol_7",
    "realized_vol_30",
]


@dataclass
class ExperimentConfig:
    start_date: str = "2018-03-01"
    end_date: str | None = None
    synthetic: bool = False
    synthetic_rows: int = 900
    sentiment_csv: str | Path | None = None
    output_dir: str | Path = "artifacts"
    vol_window: int = 7
    lookback: int = 30
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    epochs: int = 15
    hidden_size: int = 32
    batch_size: int = 32
    learning_rate: float = 1e-3
    model_types: tuple[str, ...] = ("lstm", "gru")
    feature_sets: tuple[str, ...] = ("market_only", "market_sentiment")
    seed: int = 42
    device: str = "auto"


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_sources(config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if config.synthetic:
        market, sentiment = generate_synthetic_daily(n=config.synthetic_rows, seed=config.seed)
    else:
        market = fetch_binance_daily(config.start_date, config.end_date)
        sentiment = fetch_fear_greed()

    if config.sentiment_csv is not None:
        sentiment = pd.read_csv(config.sentiment_csv)
        required = {"date", "sentiment_score"}
        missing = required.difference(sentiment.columns)
        if missing:
            raise ValueError(f"External sentiment CSV is missing columns: {', '.join(sorted(missing))}")
        sentiment["date"] = pd.to_datetime(sentiment["date"], utc=True)
        sentiment["sentiment_score"] = pd.to_numeric(sentiment["sentiment_score"], errors="coerce")
        sentiment = sentiment.dropna(subset=["date", "sentiment_score"]).sort_values("date").reset_index(drop=True)
    return market, sentiment


def _merge_features(market: pd.DataFrame, sentiment: pd.DataFrame, vol_window: int) -> pd.DataFrame:
    features = build_market_features(market, vol_window=vol_window)
    sentiment = sentiment[["date", "sentiment_score"]].copy()
    sentiment["date"] = pd.to_datetime(sentiment["date"], utc=True).dt.floor("D")
    features["date"] = pd.to_datetime(features["date"], utc=True).dt.floor("D")
    merged = features.merge(sentiment, on="date", how="left").sort_values("date").reset_index(drop=True)
    merged["sentiment_score"] = merged["sentiment_score"].ffill().fillna(0.0).clip(-1.0, 1.0)
    return merged


def _feature_columns(feature_set: str) -> list[str]:
    if feature_set == "market_only":
        return MARKET_FEATURES.copy()
    if feature_set == "market_sentiment":
        return MARKET_FEATURES + ["sentiment_score"]
    raise ValueError(f"Unknown feature set: {feature_set}")


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def _save_prediction_plot(predictions: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(predictions["date"], predictions["actual"], label="Real")
    ax.plot(predictions["date"], predictions["predicted"], label="Modelado")
    ax.set_title("Volatilidade real vs. modelada")
    ax.set_xlabel("Data")
    ax.set_ylabel("Volatilidade realizada")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _config_json(config: ExperimentConfig) -> dict:
    payload = asdict(config)
    payload["output_dir"] = str(payload["output_dir"])
    if payload["sentiment_csv"] is not None:
        payload["sentiment_csv"] = str(payload["sentiment_csv"])
    payload["model_types"] = list(payload["model_types"])
    payload["feature_sets"] = list(payload["feature_sets"])
    return payload


def run_experiment(config: ExperimentConfig) -> pd.DataFrame:
    """Run the complete TCC2 experiment matrix and persist reproducible artifacts."""
    set_seed(config.seed)
    output_root = Path(config.output_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_root / run_id
    raw_dir = run_dir / "data" / "raw"
    processed_dir = run_dir / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    market, sentiment = _load_sources(config)
    market_path = raw_dir / "btc_daily.csv"
    sentiment_path = raw_dir / "sentiment_daily.csv"
    market.to_csv(market_path, index=False)
    sentiment.to_csv(sentiment_path, index=False)

    merged = _merge_features(market, sentiment, config.vol_window)
    if len(merged) < max(100, config.lookback * 4):
        raise ValueError(
            f"Only {len(merged)} usable rows after feature engineering; "
            "increase the data period or reduce lookback."
        )
    processed_path = processed_dir / "modeling_dataset.csv"
    merged.to_csv(processed_path, index=False)

    hashes = {
        "btc_daily.csv": sha256_file(market_path),
        "sentiment_daily.csv": sha256_file(sentiment_path),
        "modeling_dataset.csv": sha256_file(processed_path),
    }
    (run_dir / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(_config_json(config), indent=2), encoding="utf-8")
    if config.synthetic:
        (run_dir / "SYNTHETIC_DATA_ONLY.txt").write_text(
            "This run uses synthetic data only for software smoke testing. "
            "It must not be reported as an academic experiment.\n",
            encoding="utf-8",
        )

    train_df, val_df, test_df = chronological_split(
        merged,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
    )
    device = _resolve_device(config.device)
    rows: list[dict] = []

    for feature_set in config.feature_sets:
        feature_cols = _feature_columns(feature_set)
        prepared = prepare_scaled_splits(
            train_df,
            val_df,
            test_df,
            feature_cols=feature_cols,
            target_col="target_volatility",
        )
        train_X, train_y = make_sequences(prepared.train_X, prepared.train_y, config.lookback)
        val_X, val_y = make_sequences(prepared.val_X, prepared.val_y, config.lookback)
        test_X, test_y = make_sequences(prepared.test_X, prepared.test_y, config.lookback)

        train_loader = _loader(train_X, train_y, config.batch_size)
        val_loader = _loader(val_X, val_y, config.batch_size)
        test_loader = _loader(test_X, test_y, config.batch_size)

        for model_type in config.model_types:
            set_seed(config.seed)
            model = SequenceRegressor(
                input_size=len(feature_cols),
                hidden_size=config.hidden_size,
                model_type=model_type,
            )
            history = train_model(
                model,
                train_loader,
                val_loader,
                epochs=config.epochs,
                learning_rate=config.learning_rate,
                device=device,
            )
            pred_scaled = predict_model(model, test_loader, device=device)
            actual = prepared.target_scaler.inverse_transform(test_y).reshape(-1)
            predicted = prepared.target_scaler.inverse_transform(pred_scaled).reshape(-1)
            metric_values = regression_metrics(actual, predicted)

            exp_name = f"{model_type}_{feature_set}"
            exp_dir = run_dir / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), exp_dir / "model.pt")
            pd.DataFrame(history).to_csv(exp_dir / "history.csv", index=False)
            pred_dates = test_df["date"].iloc[config.lookback:].reset_index(drop=True)
            predictions = pd.DataFrame(
                {
                    "date": pred_dates,
                    "actual": actual,
                    "predicted": predicted,
                }
            )
            predictions.to_csv(exp_dir / "predictions.csv", index=False)
            _save_prediction_plot(predictions, exp_dir / "predictions.png")

            rows.append(
                {
                    "model": model_type,
                    "feature_set": feature_set,
                    "mse": metric_values["mse"],
                    "rmse": metric_values["rmse"],
                    "mae": metric_values["mae"],
                    "n_train_sequences": len(train_X),
                    "n_val_sequences": len(val_X),
                    "n_test_sequences": len(test_X),
                    "device": device,
                }
            )

    metrics = pd.DataFrame(rows).sort_values(["rmse", "mae"]).reset_index(drop=True)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    metrics.attrs["run_dir"] = str(run_dir)
    return metrics


def _parse_tuple(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TCC2 Bitcoin volatility experiment")
    parser.add_argument("--synthetic", action="store_true", help="Use non-academic synthetic smoke-test data")
    parser.add_argument("--synthetic-rows", type=int, default=900)
    parser.add_argument("--start-date", default="2018-03-01")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--sentiment-csv", default=None, help="Optional daily sentiment CSV with date,sentiment_score")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--models", default="lstm,gru")
    parser.add_argument("--feature-sets", default="market_only,market_sentiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = ExperimentConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        synthetic=args.synthetic,
        synthetic_rows=args.synthetic_rows,
        output_dir=args.output_dir,
        sentiment_csv=args.sentiment_csv,
        epochs=args.epochs,
        lookback=args.lookback,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        model_types=_parse_tuple(args.models),
        feature_sets=_parse_tuple(args.feature_sets),
        seed=args.seed,
        device=args.device,
    )
    metrics = run_experiment(config)
    print(metrics.to_string(index=False))
    print(f"\nArtifacts: {metrics.attrs['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
