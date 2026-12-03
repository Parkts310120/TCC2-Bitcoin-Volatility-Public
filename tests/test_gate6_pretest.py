from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _tiny_frame(start: str, n: int = 8) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n, freq="D", tz="UTC")
    return pd.DataFrame({
        "date": dates,
        "target_date": dates + pd.Timedelta(days=1),
        "segment_id": 0,
        "realized_variance": np.linspace(0.001, 0.002, n),
        "rv_mean_7": np.linspace(0.001, 0.002, n),
        "rv_mean_30": np.linspace(0.001, 0.002, n),
        "daily_log_return": np.linspace(-0.01, 0.01, n),
        "abs_daily_log_return": np.abs(np.linspace(-0.01, 0.01, n)),
        "log_range": 0.02,
        "volume_log_change": 0.01,
        "fgi_lagged": 0.0,
        "target_log_rv": np.log(np.linspace(0.0011, 0.0021, n)),
    })


def _corpus():
    from tcc2.gate6 import TuningCorpus

    return TuningCorpus(
        run_dir=None,
        train=_tiny_frame("2020-01-01", 10),
        validation=_tiny_frame("2020-01-11", 8),
        manifest={
            "test_is_sealed": True,
            "train_sha256": "1" * 64,
            "validation_sha256": "2" * 64,
            "raw_archives": {"a.zip": "3" * 64},
        },
        sealed_test_sha256="4" * 64,
    )


def test_validation_return_history_combines_train_and_validation_without_targets():
    from tcc2.gate6_pretest import build_validation_return_history

    corpus = _corpus()
    history = build_validation_return_history(corpus)
    assert isinstance(history.index, pd.DatetimeIndex)
    assert history.index.is_monotonic_increasing
    assert len(history) == len(corpus.train) + len(corpus.validation)
    assert history.iloc[0] == corpus.train.iloc[0]["daily_log_return"]
    assert history.iloc[-1] == corpus.validation.iloc[-1]["daily_log_return"]


def test_econometric_validation_retains_failure_instead_of_dropping_model(monkeypatch):
    import tcc2.gate6_pretest as pretest

    @dataclass
    class Cost:
        wall_seconds: float = 1.25
        rss_peak_observed_bytes: int = 100
        hardware: str = "cpu"
        platform: str = "test"
        python_version: str = "3.x"
        package_versions: dict | None = None

    @dataclass
    class Result:
        model: str
        metrics: dict
        qlike_floor_count: int
        cost: Cost
        metadata: dict
        warnings: list
        predictions: np.ndarray
        origin_dates: pd.DatetimeIndex

    def fake_run(name, inputs):
        if name == "egarch":
            raise RuntimeError("convergence failure at forecast origin 2025-01-01")
        return Result(
            model=name,
            metrics={"qlike": 0.2, "mse": 1.0, "rmse": 1.0, "mae": 1.0},
            qlike_floor_count=0,
            cost=Cost(package_versions={"arch": "x"}),
            metadata={"fit_seconds": 1.0},
            warnings=[],
            predictions=np.array([0.1]),
            origin_dates=pd.DatetimeIndex([pd.Timestamp("2025-01-01", tz="UTC")]),
        )

    monkeypatch.setattr(pretest, "run_candidate_model", fake_run)
    rows = pretest.run_econometric_validation(_corpus())
    assert list(rows["model"]) == ["garch", "egarch"]
    assert rows.loc[rows["model"] == "garch", "status"].item() == "ok"
    failed = rows.loc[rows["model"] == "egarch"].iloc[0]
    assert failed["status"] == "error"
    assert "convergence failure" in failed["error"]


def test_information_ablation_freezes_selected_architecture_and_common_origins(monkeypatch):
    import tcc2.gate6_pretest as pretest

    calls = []

    def fake_grid(model, corpus, features, **kwargs):
        config = kwargs["grid"][0]
        calls.append((model, tuple(features), config, kwargs["common_max_lookback"], kwargs["seeds"]))
        return pd.DataFrame([{
            "model": model,
            "config_key": config.key,
            "lookback": config.lookback,
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "status": "ok",
            "error": "",
            "validation_qlike": 0.1,
            "validation_origins": 279,
        }])

    monkeypatch.setattr(pretest, "run_recurrent_grid", fake_grid)
    selected = {
        "lstm": {"lookback": 7, "hidden_size": 64, "num_layers": 1, "dropout": 0.0},
        "gru": {"lookback": 7, "hidden_size": 64, "num_layers": 2, "dropout": 0.0},
    }
    rows = pretest.run_information_ablation(_corpus(), selected, seeds=(17, 42, 73))
    assert len(rows) == 6
    assert set(rows["information_set"]) == {"I0_VOL", "I1_MARKET", "I2_MARKET_FGI"}
    assert all(call[3] == 60 for call in calls)
    assert all(call[4] == (17, 42, 73) for call in calls)
    lstm_configs = {call[2].key for call in calls if call[0] == "lstm"}
    gru_configs = {call[2].key for call in calls if call[0] == "gru"}
    assert lstm_configs == {"lb7_h64_l1_d0.0"}
    assert gru_configs == {"lb7_h64_l2_d0.0"}


def test_capacity_grid_and_manifest_are_frozen_pretest(monkeypatch):
    import tcc2.gate6_pretest as pretest

    captured = {}

    def fake_grid(model, corpus, features, **kwargs):
        captured["model"] = model
        captured["grid"] = kwargs["grid"]
        captured["common_max_lookback"] = kwargs["common_max_lookback"]
        captured["seeds"] = kwargs["seeds"]
        return pd.DataFrame([{
            "model": model,
            "config_key": cfg.key,
            "lookback": cfg.lookback,
            "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers,
            "dropout": cfg.dropout,
            "status": "ok",
            "error": "",
            "validation_qlike": 0.2,
            "parameter_count": 10,
            "training_seconds": 1.0,
            "inference_seconds": 0.1,
            "validation_origins": 279,
        } for cfg in kwargs["grid"]])

    monkeypatch.setattr(pretest, "run_recurrent_grid", fake_grid)
    capacity = pretest.run_capacity_experiment(_corpus())
    assert [cfg.hidden_size for cfg in captured["grid"]] == [16, 32, 64, 128]
    assert all(cfg.lookback == 30 and cfg.num_layers == 1 and cfg.dropout == 0.0 for cfg in captured["grid"])
    assert captured["common_max_lookback"] == 60
    assert captured["seeds"] == (17, 42, 73)
    assert len(capacity) == 4

    selected = {
        "lstm": {"config_key": "lb7_h64_l1_d0.0", "lookback": 7},
        "gru": {"config_key": "lb7_h64_l2_d0.0", "lookback": 7},
    }
    payload = pretest.build_selection_manifest_payload(
        corpus=_corpus(),
        selected=selected,
        gate5_sha="5" * 40,
        gate6_sha="6" * 40,
        validation_tables={"capacity": capacity},
        artifact_hashes={"capacity": "7" * 64},
        environment={"python": "3.x"},
    )
    assert payload["test_opened"] is False
    assert payload["sealed_test_sha256"] == "4" * 64
    assert payload["gate5_sha"] == "5" * 40
    assert payload["gate6_sha"] == "6" * 40
    assert payload["selected"] == selected
    assert payload["capacity_experiment"] == {
        "model": "lstm", "information_set": "I1_MARKET", "lookback": 30,
        "num_layers": 1, "hidden_sizes": [16, 32, 64, 128], "seeds": [17, 42, 73],
    }
    assert len(payload["validation_tables"]["capacity"]) == 4


def test_pretest_components_support_single_unit_resume_filters(monkeypatch):
    import tcc2.gate6_pretest as pretest

    economic_calls = []

    @dataclass
    class Cost:
        wall_seconds: float = 0.1
        rss_peak_observed_bytes: int = 1
        hardware: str = "cpu"
        platform: str = "test"
        python_version: str = "3.x"
        package_versions: dict | None = None

    @dataclass
    class Result:
        model: str
        metrics: dict
        qlike_floor_count: int
        cost: Cost
        metadata: dict
        warnings: list
        predictions: np.ndarray
        origin_dates: pd.DatetimeIndex

    def fake_candidate(name, inputs):
        economic_calls.append(name)
        return Result(
            model=name,
            metrics={"qlike": 0.2, "mse": 1.0, "rmse": 1.0, "mae": 1.0},
            qlike_floor_count=0,
            cost=Cost(package_versions={}), metadata={}, warnings=[],
            predictions=np.array([0.1]),
            origin_dates=pd.DatetimeIndex([pd.Timestamp("2025-01-01", tz="UTC")]),
        )

    grid_calls = []

    def fake_grid(model, corpus, features, **kwargs):
        cfg = kwargs["grid"][0]
        grid_calls.append((model, tuple(features), cfg.hidden_size))
        return pd.DataFrame([{
            "model": model, "config_key": cfg.key, "lookback": cfg.lookback,
            "hidden_size": cfg.hidden_size, "num_layers": cfg.num_layers,
            "dropout": cfg.dropout, "status": "ok", "error": "",
            "validation_qlike": 0.1, "validation_origins": 279,
        }])

    monkeypatch.setattr(pretest, "run_candidate_model", fake_candidate)
    monkeypatch.setattr(pretest, "run_recurrent_grid", fake_grid)
    assert list(pretest.run_econometric_validation(_corpus(), models=("egarch",))["model"]) == ["egarch"]

    selected = {"gru": {"lookback": 7, "hidden_size": 64, "num_layers": 2, "dropout": 0.0}}
    ablation = pretest.run_information_ablation(
        _corpus(), selected, models=("gru",), information_sets=("I2_MARKET_FGI",)
    )
    assert len(ablation) == 1
    assert ablation.iloc[0]["information_set"] == "I2_MARKET_FGI"

    capacity = pretest.run_capacity_experiment(_corpus(), hidden_sizes=(128,))
    assert len(capacity) == 1
    assert capacity.iloc[0]["hidden_size"] == 128
    assert economic_calls == ["egarch"]


def test_checkpoint_csv_is_resumable_and_preserves_first_completed_row(tmp_path):
    from tcc2.gate6_pretest import checkpoint_csv, completed_keys

    path = tmp_path / "checkpoint.csv"
    first = pd.DataFrame([{
        "model": "lstm", "information_set": "I0_VOL", "status": "ok",
        "validation_qlike": 0.25,
    }])
    table = checkpoint_csv(path, first, key_cols=("model", "information_set"))
    assert len(table) == 1
    assert completed_keys(path, key_cols=("model", "information_set")) == {("lstm", "I0_VOL")}

    duplicate = pd.DataFrame([{
        "model": "lstm", "information_set": "I0_VOL", "status": "ok",
        "validation_qlike": 999.0,
    }])
    table = checkpoint_csv(path, duplicate, key_cols=("model", "information_set"))
    assert len(table) == 1
    assert table.iloc[0]["validation_qlike"] == 0.25
