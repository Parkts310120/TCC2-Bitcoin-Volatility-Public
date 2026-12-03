import torch
from tcc2.models import SequenceRegressor


def test_lstm_output_shape():
    model = SequenceRegressor(input_size=4, hidden_size=8, model_type='lstm')
    x = torch.randn(5, 10, 4)
    y = model(x)
    assert y.shape == (5, 1)


def test_gru_output_shape():
    model = SequenceRegressor(input_size=3, hidden_size=8, model_type='gru')
    x = torch.randn(7, 12, 3)
    y = model(x)
    assert y.shape == (7, 1)


def test_invalid_model_type_raises():
    try:
        SequenceRegressor(input_size=2, model_type='rnn')
    except ValueError as exc:
        assert 'lstm' in str(exc).lower() and 'gru' in str(exc).lower()
    else:
        raise AssertionError('Expected ValueError')
