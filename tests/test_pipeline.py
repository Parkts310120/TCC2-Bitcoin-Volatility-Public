from pathlib import Path

from tcc2.pipeline import ExperimentConfig, run_experiment


def test_synthetic_pipeline_writes_metrics_and_predictions(tmp_path: Path):
    config = ExperimentConfig(
        synthetic=True,
        synthetic_rows=150,
        output_dir=tmp_path,
        epochs=1,
        lookback=8,
        hidden_size=6,
        batch_size=16,
        model_types=('lstm',),
        feature_sets=('market_only', 'market_sentiment'),
        seed=11,
    )
    metrics = run_experiment(config)
    assert len(metrics) == 2
    assert set(metrics['feature_set']) == {'market_only', 'market_sentiment'}
    assert set(metrics['model']) == {'lstm'}
    assert metrics[['mse', 'rmse', 'mae']].notna().all().all()

    run_dir = Path(metrics.attrs['run_dir'])
    assert (run_dir / 'metrics.csv').exists()
    assert (run_dir / 'hashes.json').exists()
    for feature_set in ('market_only', 'market_sentiment'):
        assert (run_dir / f'lstm_{feature_set}' / 'predictions.csv').exists()


def test_synthetic_source_can_be_overridden_by_external_sentiment_csv(tmp_path: Path):
    import pandas as pd
    from tcc2.pipeline import _load_sources

    dates = pd.date_range('2022-01-01', periods=150, freq='D', tz='UTC')
    custom = pd.DataFrame({'date': dates, 'sentiment_score': 0.25})
    sentiment_path = tmp_path / 'sentiment.csv'
    custom.to_csv(sentiment_path, index=False)

    market, sentiment = _load_sources(ExperimentConfig(
        synthetic=True,
        synthetic_rows=150,
        sentiment_csv=sentiment_path,
    ))
    assert len(market) == 150
    assert len(sentiment) == 150
    assert (sentiment['sentiment_score'] == 0.25).all()
