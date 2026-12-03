from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Iterable

import pandas as pd

from .binance_archive import download_binance_5m_archives, load_binance_5m_archives
from .dataset import Gate5Splits, assign_train_regimes, build_gate5_splits
from .information import I2_FEATURES, build_information_sets
from .integrity import sha256_file
from .realized import build_daily_realized_variance
from .sources import fetch_fear_greed


@dataclass(frozen=True)
class Gate5Config:
    symbol: str = "BTCUSDT"
    interval: str = "5m"
    start_date: str = "2020-01-01"
    end_date: str = "2026-09-30"
    warmup_start: str = "2019-11-01"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    lookbacks: tuple[int, ...] = (7, 14, 30, 60)
    seeds: tuple[int, ...] = (17, 42, 73)
    primary_metric: str = "qlike"
    neural_hidden_sizes: tuple[int, ...] = (32, 64)
    recurrent_layers: tuple[int, ...] = (1, 2)
    dropout_values: tuple[float, ...] = (0.0, 0.2)
    learning_rate: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 200
    patience: int = 20
    capacity_hidden_sizes: tuple[int, ...] = (16, 32, 64, 128)
    capacity_lookback: int = 30
    capacity_layers: int = 1
    output_dir: str | Path = "artifacts/gate5"
    cache_dir: str | Path = ".cache/binance"


@dataclass
class PreparedGate5Data:
    archive_paths: list[Path]
    intraday: pd.DataFrame
    quality_report: pd.DataFrame
    daily: pd.DataFrame
    fgi: pd.DataFrame
    modeling: pd.DataFrame
    splits: Gate5Splits
    train_regimes: pd.DataFrame
    val_regimes: pd.DataFrame
    test_regimes: pd.DataFrame
    regime_thresholds: dict[str, float]


@dataclass
class Gate5Results:
    run_dir: Path
    status: str
    prepared: PreparedGate5Data


def _config_payload(config: Gate5Config) -> dict:
    payload = asdict(config)
    payload["output_dir"] = str(payload["output_dir"])
    payload["cache_dir"] = str(payload["cache_dir"])
    for key in (
        "lookbacks", "seeds", "neural_hidden_sizes", "recurrent_layers",
        "dropout_values", "capacity_hidden_sizes",
    ):
        payload[key] = list(payload[key])
    return payload


def _config_sha256(config: Gate5Config) -> str:
    canonical = json.dumps(_config_payload(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _git_commit_sha() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_repo_root(),
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _environment_payload() -> dict:
    packages: dict[str, str] = {}
    for name in ("numpy", "pandas", "scikit-learn", "torch", "scipy", "arch", "psutil"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    return {
        "python": sys.version.split()[0],
        "packages": packages,
        "commit_sha": _git_commit_sha(),
    }


def _run_dir(config: Gate5Config, label: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(config.output_dir) / f"{stamp}_{label}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def prepare_gate5_data(config: Gate5Config) -> PreparedGate5Data:
    archives = download_binance_5m_archives(
        start_date=config.start_date,
        end_date=config.end_date,
        cache_dir=Path(config.cache_dir),
        symbol=config.symbol,
        interval=config.interval,
        warmup_start=config.warmup_start,
    )
    intraday = load_binance_5m_archives(archives)
    daily, quality_report = build_daily_realized_variance(intraday)
    fgi = fetch_fear_greed()
    modeling = build_information_sets(daily, fgi)
    splits = build_gate5_splits(
        modeling,
        start_date=config.start_date,
        end_date=config.end_date,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        required_feature_cols=I2_FEATURES,
    )
    train, val, test, thresholds = assign_train_regimes(
        splits.train,
        splits.val,
        splits.test,
    )
    return PreparedGate5Data(
        archive_paths=[Path(path) for path in archives],
        intraday=intraday,
        quality_report=quality_report,
        daily=daily,
        fgi=fgi,
        modeling=modeling,
        splits=splits,
        train_regimes=train,
        val_regimes=val,
        test_regimes=test,
        regime_thresholds=thresholds,
    )


def _date_summary(frame: pd.DataFrame) -> dict:
    dates = pd.to_datetime(frame["date"], utc=True)
    return {
        "rows": int(len(frame)),
        "min_date": dates.min().isoformat(),
        "max_date": dates.max().isoformat(),
    }


def _dataframe_sha256(frame: pd.DataFrame) -> str:
    canonical = frame.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _persist_prepared(config: Gate5Config, prepared: PreparedGate5Data, run_dir: Path) -> dict:
    (run_dir / "config.json").write_text(
        json.dumps(_config_payload(config), indent=2, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(
        json.dumps(_environment_payload(), indent=2, sort_keys=True), encoding="utf-8"
    )

    intraday_path = run_dir / "normalized_5m.csv"
    quality_path = run_dir / "quality_report.csv"
    daily_path = run_dir / "daily_realized_variance.csv"
    modeling_path = run_dir / "modeling_dataset.csv"
    prepared.intraday.to_csv(intraday_path, index=False)
    prepared.quality_report.to_csv(quality_path, index=False)
    prepared.daily.to_csv(daily_path, index=False)
    prepared.modeling.to_csv(modeling_path, index=False)

    split_manifest = {
        "train": _date_summary(prepared.splits.train),
        "val": _date_summary(prepared.splits.val),
        "test": _date_summary(prepared.splits.test),
        "test_is_sealed": True,
        "common_sample_policy": "complete-case I2 features filtered after target alignment and before split boundaries",
        "required_feature_cols": list(I2_FEATURES),
    }
    split_path = run_dir / "split_manifest.json"
    split_path.write_text(
        json.dumps(split_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    raw_hashes = {path.name: sha256_file(path) for path in prepared.archive_paths}
    hashes = {
        "raw_archives": raw_hashes,
        "normalized_5m": sha256_file(intraday_path),
        "daily_rv": sha256_file(daily_path),
        "modeling_dataset": sha256_file(modeling_path),
        "split_manifest": sha256_file(split_path),
    }
    (run_dir / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "regime_thresholds.json").write_text(
        json.dumps(prepared.regime_thresholds, indent=2, sort_keys=True), encoding="utf-8"
    )
    return hashes


def run_gate5_smoke(config: Gate5Config) -> Path:
    prepared = prepare_gate5_data(config)
    run_dir = _run_dir(config, "smoke")
    _persist_prepared(config, prepared, run_dir)
    (run_dir / "SMOKE_ONLY.txt").write_text(
        "Real-data engineering smoke only. This run does not open or score the sealed scientific test set.\n",
        encoding="utf-8",
    )
    return run_dir


def run_gate5_tuning_prep(config: Gate5Config) -> Path:
    prepared = prepare_gate5_data(config)
    run_dir = _run_dir(config, "tuning_inputs")
    (run_dir / "config.json").write_text(
        json.dumps(_config_payload(config), indent=2, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(
        json.dumps(_environment_payload(), indent=2, sort_keys=True), encoding="utf-8"
    )
    train_path = run_dir / "train.csv"
    val_path = run_dir / "validation.csv"
    prepared.train_regimes.to_csv(train_path, index=False)
    prepared.val_regimes.to_csv(val_path, index=False)
    (run_dir / "regime_thresholds.json").write_text(
        json.dumps(prepared.regime_thresholds, indent=2, sort_keys=True), encoding="utf-8"
    )
    manifest = {
        "train": _date_summary(prepared.splits.train),
        "validation": _date_summary(prepared.splits.val),
        "sealed_test": _date_summary(prepared.splits.test),
        "test_is_sealed": True,
        "sealed_test_sha256": _dataframe_sha256(prepared.splits.test),
        "train_sha256": sha256_file(train_path),
        "validation_sha256": sha256_file(val_path),
        "raw_archives": {path.name: sha256_file(path) for path in prepared.archive_paths},
        "common_sample_policy": "complete-case I2 features filtered after target alignment and before split boundaries",
        "required_feature_cols": list(I2_FEATURES),
    }
    (run_dir / "tuning_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "TUNING_INPUTS_READY.txt").write_text(
        "Validation-only tuning inputs. Sealed-test rows and targets are not persisted here.\n",
        encoding="utf-8",
    )
    return run_dir


def run_gate5_experiment(config: Gate5Config, open_sealed_test: bool = False) -> Gate5Results:
    if not open_sealed_test:
        raise PermissionError(
            "sealed test remains closed; validation-only model selection must finish before Gate 6 final evaluation"
        )
    prepared = prepare_gate5_data(config)
    run_dir = _run_dir(config, "sealed_open")
    _persist_prepared(config, prepared, run_dir)
    marker = {
        "sealed_test_opened": True,
        "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        "commit_sha": _git_commit_sha(),
        "config_sha256": _config_sha256(config),
        "sealed_test_sha256": _dataframe_sha256(prepared.splits.test),
        "status": "opened_for_gate6_evaluation",
        "note": "Gate 5 records the irreversible opening event; scientific scoring belongs to Gate 6.",
    }
    marker_path = run_dir / "SEALED_TEST_OPENED.json"
    with marker_path.open("x", encoding="utf-8") as handle:
        json.dump(marker, handle, indent=2, sort_keys=True)
    return Gate5Results(run_dir=run_dir, status="opened_for_gate6_evaluation", prepared=prepared)


def _build_config_from_args(args: argparse.Namespace) -> Gate5Config:
    return Gate5Config(
        start_date=args.start_date,
        end_date=args.end_date,
        warmup_start=args.warmup_start,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TCC2 Gate 5 real-data pipeline")
    parser.add_argument("mode", choices=("prepare", "smoke", "tune", "final-test"))
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--end-date", default="2026-09-30")
    parser.add_argument("--warmup-start", default="2019-11-01")
    parser.add_argument("--output-dir", default="artifacts/gate5")
    parser.add_argument("--cache-dir", default=".cache/binance")
    parser.add_argument("--open-sealed-test", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    config = _build_config_from_args(args)

    if args.mode in {"prepare", "smoke"}:
        run_dir = run_gate5_smoke(config)
        print(f"Gate 5 real-data smoke artifacts: {run_dir}")
        return 0
    if args.mode == "tune":
        run_dir = run_gate5_tuning_prep(config)
        print(f"Validation-only tuning inputs: {run_dir}")
        return 0
    result = run_gate5_experiment(config, open_sealed_test=args.open_sealed_test)
    print(f"Sealed-test opening recorded at: {result.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
