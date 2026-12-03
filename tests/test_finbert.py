import numpy as np
import pandas as pd

from tcc2.finbert import aggregate_scored_headlines


def test_aggregate_scored_headlines_uses_positive_minus_negative_and_daily_mean():
    scored = pd.DataFrame({
        'date': ['2024-01-01T10:00:00Z', '2024-01-01T18:00:00Z', '2024-01-02T12:00:00Z'],
        'positive': [0.8, 0.2, 0.1],
        'negative': [0.1, 0.5, 0.7],
        'neutral': [0.1, 0.3, 0.2],
    })
    out = aggregate_scored_headlines(scored)
    assert list(out.columns) == ['date', 'sentiment_score', 'news_count']
    assert len(out) == 2
    # Day 1: ((.8-.1) + (.2-.5)) / 2 = .2
    assert np.isclose(out.loc[0, 'sentiment_score'], 0.2)
    assert out.loc[0, 'news_count'] == 2
    assert np.isclose(out.loc[1, 'sentiment_score'], -0.6)
