from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .cost import count_trainable_parameters
from .metrics import qlike
from .models import SequenceRegressor


@dataclass
class RecurrentRun:
    model: nn.Module
    history: list[dict[str, float]]
    best_epoch: int
    best_val_qlike: float
    training_seconds: float


@dataclass
class EnsembleForecast:
    model_type: str
    seeds: tuple[int, ...]
    seed_predictions: dict[int, np.ndarray]
    seed_val_qlike: dict[int, float]
    ensemble_predictions: np.ndarray
    parameter_count: int
    training_seconds: float
    inference_seconds: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    learning_rate: float,
    device: str | torch.device,
) -> list[dict[str, float]]:
    """Legacy MVP trainer: optimize and select by validation MSE on scaled target."""
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    device = torch.device(device)
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                pred = model(batch_X)
                val_losses.append(float(criterion(pred, batch_y).cpu()))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return history


def predict_model(model: nn.Module, loader: DataLoader, *, device: str | torch.device) -> np.ndarray:
    device = torch.device(device)
    model.to(device)
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch_X, _ in loader:
            pred = model(batch_X.to(device)).detach().cpu().numpy()
            chunks.append(pred)
    if not chunks:
        return np.empty((0, 1), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def _loader_targets(loader: DataLoader) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for _, batch_y in loader:
        chunks.append(batch_y.detach().cpu().numpy())
    if not chunks:
        return np.empty((0, 1), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def train_recurrent_gate5(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    max_epochs: int = 200,
    patience: int = 20,
    learning_rate: float = 1e-3,
    device: str | torch.device = "cpu",
) -> RecurrentRun:
    """Train on log(RV), selecting/restoring the epoch with lowest validation QLIKE."""
    if max_epochs < 1:
        raise ValueError("max_epochs must be >= 1")
    if patience < 1:
        raise ValueError("patience must be >= 1")
    device_obj = torch.device(device)
    model.to(device_obj)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    val_true_log = _loader_targets(val_loader).reshape(-1)
    if len(val_true_log) == 0:
        raise ValueError("validation loader must not be empty")

    history: list[dict[str, float]] = []
    best_qlike = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    started = perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device_obj)
            batch_y = batch_y.to(device_obj)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        if not train_losses:
            raise ValueError("training loader must not be empty")

        pred_log = predict_model(model, val_loader, device=device_obj).reshape(-1)
        if pred_log.shape != val_true_log.shape:
            raise ValueError("validation prediction/target alignment mismatch")
        val_qlike, _ = qlike(np.exp(val_true_log), np.exp(pred_log))
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_qlike": float(val_qlike)})

        if val_qlike < best_qlike - 1e-12:
            best_qlike = float(val_qlike)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    return RecurrentRun(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_qlike=best_qlike,
        training_seconds=float(perf_counter() - started),
    )


def run_seed_ensemble(
    *,
    model_type: str,
    input_size: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    seeds: tuple[int, ...] = (17, 42, 73),
    hidden_size: int = 32,
    num_layers: int = 1,
    dropout: float = 0.0,
    max_epochs: int = 200,
    patience: int = 20,
    learning_rate: float = 1e-3,
    device: str | torch.device = "cpu",
) -> EnsembleForecast:
    if not seeds:
        raise ValueError("at least one seed is required")

    seed_predictions: dict[int, np.ndarray] = {}
    seed_val_qlike: dict[int, float] = {}
    training_seconds = 0.0
    inference_seconds = 0.0
    parameter_count = 0

    for seed in seeds:
        set_seed(int(seed))
        model = SequenceRegressor(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            model_type=model_type,
        )
        parameter_count = count_trainable_parameters(model)
        run = train_recurrent_gate5(
            model,
            train_loader,
            val_loader,
            max_epochs=max_epochs,
            patience=patience,
            learning_rate=learning_rate,
            device=device,
        )
        training_seconds += run.training_seconds
        seed_val_qlike[int(seed)] = run.best_val_qlike

        started = perf_counter()
        pred_log = predict_model(run.model, test_loader, device=device).reshape(-1)
        inference_seconds += perf_counter() - started
        seed_predictions[int(seed)] = np.exp(pred_log)

    aligned_lengths = {len(value) for value in seed_predictions.values()}
    if len(aligned_lengths) != 1:
        raise ValueError("seed forecasts are not aligned")
    stacked = np.stack([seed_predictions[int(seed)] for seed in seeds])
    ensemble = stacked.mean(axis=0)

    return EnsembleForecast(
        model_type=model_type,
        seeds=tuple(int(seed) for seed in seeds),
        seed_predictions=seed_predictions,
        seed_val_qlike=seed_val_qlike,
        ensemble_predictions=ensemble,
        parameter_count=parameter_count,
        training_seconds=float(training_seconds),
        inference_seconds=float(inference_seconds),
    )
