from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from tcc2.gate5_pipeline import Gate5Config, run_gate5_experiment
from tcc2.gate6_final import evaluate_prepared


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(['git', *args], text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description='One-time Gate 6 sealed-test evaluation')
    parser.add_argument('--selection-manifest', type=Path, default=Path('docs/experiments/2026-10-07-gate6-model-selection-manifest.json'))
    parser.add_argument('--gate5-output-dir', type=Path, default=Path('artifacts/gate5'))
    parser.add_argument('--cache-dir', type=Path, default=Path('.cache/binance'))
    parser.add_argument('--final-output-root', type=Path, default=Path('artifacts/gate6/final-results'))
    args = parser.parse_args()

    manifest = json.loads(args.selection_manifest.read_text(encoding='utf-8'))
    if manifest.get('test_opened') is not False or manifest.get('sealed_test_access_state_at_lock') != 'CLOSED':
        raise RuntimeError('selection manifest does not prove a closed sealed test at lock time')
    commitment = str(manifest['sealed_test_sha256'])
    if len(commitment) != 64:
        raise RuntimeError('invalid sealed-test commitment')
    existing = list(args.gate5_output_dir.rglob('SEALED_TEST_OPENED.json')) if args.gate5_output_dir.exists() else []
    if existing:
        raise RuntimeError(f'sealed test was already opened; refusing a second opening: {existing[0]}')

    local_head = git('rev-parse', 'HEAD')
    remote_line = git('ls-remote', 'origin', 'refs/heads/feat/gate6-real-experiments')
    remote_head = remote_line.split()[0] if remote_line else ''
    if local_head != remote_head:
        raise RuntimeError(f'final runner is not frozen on remote: local={local_head} remote={remote_head}')
    selection_commit = git('log', '-1', '--format=%H', '--', str(args.selection_manifest))
    selection_sha = sha256_file(args.selection_manifest)

    config = Gate5Config(output_dir=args.gate5_output_dir, cache_dir=args.cache_dir)
    opened = run_gate5_experiment(config, open_sealed_test=True)
    marker_path = opened.run_dir / 'SEALED_TEST_OPENED.json'
    marker = json.loads(marker_path.read_text(encoding='utf-8'))
    observed = str(marker['sealed_test_sha256'])
    print(f'SEALED_OPEN_RUN={opened.run_dir}', flush=True)
    print(f'COMMITTED_SHA={commitment}', flush=True)
    print(f'OBSERVED_SHA={observed}', flush=True)
    if observed != commitment:
        raise RuntimeError('SEALED TEST HASH MISMATCH: aborting before scoring')
    if str(marker.get('commit_sha')) != local_head:
        raise RuntimeError('sealed-opening marker code SHA does not match frozen final runner SHA')

    final_dir = args.final_output_root / opened.run_dir.name
    summary = evaluate_prepared(
        opened.prepared, manifest['selected'], final_dir,
        sealed_test_sha256=observed,
        selection_manifest_sha256=selection_sha,
        selection_manifest_commit=selection_commit,
        final_runner_sha=local_head,
    )
    print('FINAL_OUTPUT_DIR=' + str(final_dir), flush=True)
    print('FINAL_SUMMARY=' + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
