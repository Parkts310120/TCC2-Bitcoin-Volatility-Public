import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tcc2.models import SequenceRegressor
from tcc2.training import train_model


def test_train_model_returns_finite_epoch_history():
    torch.manual_seed(1)
    X = torch.randn(32, 6, 3)
    y = (0.2 * X[:, -1, :1] + 0.1).clone()
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=False)
    model = SequenceRegressor(input_size=3, hidden_size=6, model_type='lstm')
    history = train_model(
        model,
        loader,
        loader,
        epochs=2,
        learning_rate=1e-2,
        device='cpu',
    )
    assert len(history) == 2
    assert all(np.isfinite(row['train_loss']) for row in history)
    assert all(np.isfinite(row['val_loss']) for row in history)


def _gate5_loader(n: int, input_size: int = 2, seed: int = 123):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4, input_size)).astype(np.float32)
    variance = 0.001 + 0.0002 * (1.0 + X[:, -1, 0]) ** 2
    y_log = np.log(variance).astype(np.float32).reshape(-1, 1)
    return DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y_log)),
        batch_size=8,
        shuffle=False,
    )


def test_train_recurrent_gate5_defaults_and_early_stopping_use_validation_qlike():
    import inspect

    from tcc2.metrics import qlike
    from tcc2.training import predict_model, train_recurrent_gate5

    signature = inspect.signature(train_recurrent_gate5)
    assert signature.parameters['max_epochs'].default == 200
    assert signature.parameters['patience'].default == 20

    train_loader = _gate5_loader(24, seed=1)
    val_loader = _gate5_loader(16, seed=2)
    model = SequenceRegressor(input_size=2, hidden_size=4, model_type='lstm')
    run = train_recurrent_gate5(
        model,
        train_loader,
        val_loader,
        max_epochs=10,
        patience=2,
        learning_rate=0.0,
        device='cpu',
    )
    assert len(run.history) == 3
    assert run.best_epoch == 1
    assert np.isclose(run.best_val_qlike, min(row['val_qlike'] for row in run.history))

    pred_log = predict_model(run.model, val_loader, device='cpu').reshape(-1)
    true_log = np.concatenate([batch_y.numpy().reshape(-1) for _, batch_y in val_loader])
    manual_qlike, _ = qlike(np.exp(true_log), np.exp(pred_log))
    assert np.isclose(run.best_val_qlike, manual_qlike)


def test_seed_ensemble_uses_frozen_three_seeds_and_arithmetic_mean():
    from tcc2.training import run_seed_ensemble

    train_loader = _gate5_loader(24, seed=3)
    val_loader = _gate5_loader(16, seed=4)
    test_loader = _gate5_loader(12, seed=5)
    result = run_seed_ensemble(
        model_type='gru',
        input_size=2,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        hidden_size=4,
        max_epochs=1,
        patience=1,
        device='cpu',
    )
    assert set(result.seed_predictions) == {17, 42, 73}
    stacked = np.stack([result.seed_predictions[seed] for seed in (17, 42, 73)])
    assert np.allclose(result.ensemble_predictions, stacked.mean(axis=0))
    assert (result.ensemble_predictions > 0).all()
    assert result.parameter_count > 0
    assert result.training_seconds >= 0.0
    assert result.inference_seconds >= 0.0
