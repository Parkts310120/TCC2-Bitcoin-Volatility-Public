from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tcc2.gate6 import choose_best_config, load_tuning_corpus, recurrent_grid, run_recurrent_grid
from tcc2.information import I1_FEATURES


def _checkpoint(path: Path, row: pd.DataFrame) -> pd.DataFrame:
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, row], ignore_index=True)
        combined = combined.drop_duplicates(['model', 'config_key'], keep='first')
    else:
        combined = row.copy()
    tmp = path.with_suffix(path.suffix + '.tmp')
    combined.to_csv(tmp, index=False)
    tmp.replace(path)
    return combined


def _run_model(model: str, corpus, output_dir: Path) -> pd.DataFrame:
    checkpoint = output_dir / f'{model}_validation_grid.csv'
    existing = pd.read_csv(checkpoint) if checkpoint.exists() else pd.DataFrame()
    completed = set(existing['config_key']) if not existing.empty else set()
    grid = recurrent_grid()
    for index, config in enumerate(grid, start=1):
        if config.key in completed:
            print(f'[{model}] skip {index}/{len(grid)} {config.key}', flush=True)
            continue
        print(f'[{model}] run {index}/{len(grid)} {config.key}', flush=True)
        row = run_recurrent_grid(
            model,
            corpus,
            I1_FEATURES,
            grid=[config],
            seeds=(17, 42, 73),
            common_max_lookback=60,
            batch_size=32,
            max_epochs=200,
            patience=20,
            learning_rate=1e-3,
            device='cpu',
        )
        existing = _checkpoint(checkpoint, row)
        result = row.iloc[0]
        print(
            f"[{model}] {config.key} status={result['status']} "
            f"qlike={result.get('validation_qlike')} seconds={result.get('training_seconds')}",
            flush=True,
        )
    return pd.read_csv(checkpoint)


def main() -> int:
    parser = argparse.ArgumentParser(description='Gate 6 validation-only recurrent tuning')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/gate6/tuning-results'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_tuning_corpus(args.corpus)
    tables = {}
    selected = {}
    for model in ('lstm', 'gru'):
        table = _run_model(model, corpus, args.output_dir)
        tables[model] = table
        best = choose_best_config(table)
        selected[model] = {
            key: best[key]
            for key in (
                'config_key', 'validation_qlike', 'parameter_count', 'lookback',
                'num_layers', 'hidden_size', 'dropout', 'validation_origins',
            )
        }
        print(f'[{model}] SELECTED {selected[model]}', flush=True)

    summary = {
        'sealed_test_sha256': corpus.sealed_test_sha256,
        'test_opened': False,
        'selection_metric': 'validation_qlike',
        'information_set': 'I1_MARKET',
        'common_max_lookback': 60,
        'selected': selected,
    }
    path = args.output_dir / 'architecture_selection_preview.json'
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    tmp.replace(path)
    print(f'preview={path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
