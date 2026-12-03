from __future__ import annotations

from tcc2.cost import count_trainable_parameters, measure_process_cost
from tcc2.models import SequenceRegressor


def test_count_trainable_parameters_matches_known_tiny_lstm_and_gru():
    lstm = SequenceRegressor(input_size=3, hidden_size=4, num_layers=1, model_type='lstm')
    gru = SequenceRegressor(input_size=3, hidden_size=4, num_layers=1, model_type='gru')
    assert count_trainable_parameters(lstm) == 149
    assert count_trainable_parameters(gru) == 113


def test_measure_process_cost_returns_result_timing_memory_hardware_and_versions():
    result, cost = measure_process_cost(lambda x, y: x + y, 2, 5)
    assert result == 7
    assert cost.wall_seconds >= 0.0
    assert cost.rss_peak_observed_bytes >= 0
    assert cost.hardware
    assert cost.platform
    assert cost.python_version
    assert 'numpy' in cost.package_versions
    assert 'torch' in cost.package_versions
