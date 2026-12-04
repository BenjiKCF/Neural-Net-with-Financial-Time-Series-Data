#!/usr/bin/env python3
"""Verify one reservoir fit privately and compare paired, distributable audit records."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path


MODELS = ('official_m2fmoe', 'mira_innovation')
OFFICIAL = 'f306df4f186594dfedd2f856b2d8a67ab8e678c8'
MIRA = 'ca28389a858c164e53d8a6ac769eaf9dbbaf4ac0'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def publish(args):
    import numpy as np
    import torch
    from financial_ts.hydrology_protocol import load_prepared, rolling_metrics

    root, out = args.result, args.output
    run = root / f'seed-{args.seed}'
    protocol, summary = read(root/'protocol.json'), read(root/'summary.json')
    result, history = read(run/'result.json'), read(run/'history.json')
    check(summary['protocol_sha256'] == sha(root/'protocol.json'), 'Protocol digest differs')
    check(summary['results'] == [result] and result['seed'] == args.seed, 'Seed result differs')
    check(all(x['model'] == args.model for x in (summary, protocol, result)), 'Wrong arm')
    check(all((x['reservoir'], x['seeds']) == (args.reservoir, [args.seed])
              for x in (summary, protocol)), 'Wrong reservoir or seeds')
    expected_source = OFFICIAL if args.model == MODELS[0] else MIRA
    check((protocol['source_commit'], protocol['mira_commit']) == (expected_source, MIRA), 'Wrong source')
    check(protocol['epochs'] == result['epochs_completed'] == 60 and protocol['patience'] == 0,
          'Incomplete 60-epoch schedule')
    check([row['epoch'] for row in history] == list(range(1, 61)), 'Incomplete epoch history')
    best = min(history[20:], key=lambda row: row['validation_sse'])
    check((result['best_epoch'], result['best_validation_sse']) ==
          (best['epoch'], best['validation_sse']), 'Wrong validation checkpoint')
    check(set(result['file_sha256']) == {'best.pt', 'history.json', 'valid.npz', 'test.npz'},
          'Incomplete file roster')
    check(all(sha(run/f) == digest for f, digest in result['file_sha256'].items()), 'File digest differs')
    state = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
    check(state and all(torch.isfinite(t).all() for t in state.values()), 'Invalid checkpoint')
    dataset = load_prepared(args.prepared, expected_sha256=protocol['prepared_sha256'])
    out.mkdir(parents=True, exist_ok=True)
    # Match arrays in their canonical order and dtype. Archive predictions and coordinates only.
    paired = {split+'_origins': hashlib.sha256(dataset.origins(split).astype('<i8').tobytes()).hexdigest()
              for split in ('train', 'valid', 'test')}
    paired['dataset_values'] = hashlib.sha256(dataset.values.astype('<f8').tobytes()).hexdigest()
    paired['data_archive'] = dataset.metadata['dataset_zip_sha256']
    paired['scaler'] = [dataset.scaler_mean, dataset.scaler_std]
    export_hashes = {}
    for split, label, count in [('valid', 'validation', 60), ('test', 'test', 1086)]:
        with np.load(run/f'{split}.npz', allow_pickle=False) as saved:
            pred, truth = saved['prediction'], saved['target']
            check(pred.shape == truth.shape == (count, 72, 1), 'Wrong forecast roster/shape')
            origins = dataset.origins(split)
            np.testing.assert_array_equal(saved['origins'], origins)
            np.testing.assert_array_equal(saved['timestamps'], dataset.timestamps[origins])
            _, scaled = dataset.windows(split)
            target = torch.from_numpy(scaled) * dataset.scaler_std + dataset.scaler_mean
            np.testing.assert_array_equal(truth, target.numpy())
            paired[label+'_targets'] = hashlib.sha256(truth.astype('<f4').tobytes()).hexdigest()
            for hours in (8, 72):
                score = rolling_metrics(pred, truth, hours)
                check(score == result[label][f'{hours}h'], 'Stored forecasts disagree with scores')
                check(all(score[k] == summary['arithmetic_mean'][label][f'{hours}h'][k]
                          for k in ('rmse','mape')), 'Published metrics disagree with seed scores')
            file = out / f'{split}_forecasts.npz'
            np.savez_compressed(file, prediction=pred, origins=origins, timestamps=dataset.timestamps[origins])
            export_hashes[file.name] = sha(file)
    for src in [root/'protocol.json', root/'summary.json', run/'best.pt', run/'result.json', run/'history.json']:
        shutil.copyfile(src, out/src.name)
        export_hashes[src.name] = sha(out/src.name)
    study_keys = ('reservoir','seeds','epochs','patience','optimizer','batch_size','shuffle','learning_rate',
                  'schedule','first_eligible_epoch_one_based','evaluation','threads','device','runner_sha256')
    budget = {k:protocol[k] for k in study_keys}
    budget['learning_rates'] = [row['lr'] for row in history]
    budget['updates'] = math.ceil(len(dataset.train_origins) / protocol['batch_size']) * len(history)
    audit = dict(verified=True, model=args.model, run_id=args.run_id, checkout=args.checkout, paired=paired,
                 budget=budget, best_epoch=best['epoch'], test_origins=1086, test=result['test'],
                 published_files=export_hashes, original_receipt='result.json contains digests of private forecast/target files')
    write(out/'verification.json', audit)


def compare(args):
    records = {}
    for path in args.input.rglob('verification.json'):
        item = read(path)
        check(item['verified'] is True and item['model'] in MODELS and item['model'] not in records,
              'Unexpected or duplicate arm')
        expected = {'best.pt','result.json','history.json','summary.json','protocol.json','valid_forecasts.npz','test_forecasts.npz'}
        check(set(item['published_files']) == expected, 'Incomplete published artifact')
        for name, digest in item['published_files'].items():
            check(sha(path.parent/name) == digest, f'Changed artifact {name}')
        records[item['model']] = item
    check(set(records) == set(MODELS), 'Both verified models are required')
    official, mira = [records[k] for k in MODELS]
    for name in ('run_id','checkout','paired','budget','test_origins'):
        check(official[name] == mira[name], f'Models differ on {name}')
    check(official['run_id'] == args.run_id and official['checkout'] == args.checkout, 'Wrong workflow run')
    args.output.mkdir(parents=True, exist_ok=True)
    budget = mira['budget']
    lines = [f"## {budget['reservoir']} · model seed {budget['seeds'][0]}", '',
             f"Each model used {budget['epochs']} epochs and {budget['updates']:,} updates. All 1,086 test origins and their targets matched.", '',
             '| Horizon | Metric | Official M²FMoE | MIRA innovation | MIRA minus official |',
             '|---|---|---:|---:|---:|']
    rows = []
    for h in ('8h', '72h'):
        for key, label in (('rmse','RMSE'), ('mape_percent','MAPE (%)')):
            a,b = official['test'][h][key],mira['test'][h][key]
            check(all(math.isfinite(x) and x >= 0 for x in (a,b)), 'Nonfinite/negative metric')
            rows.append({'horizon':h, 'metric':key, 'official_m2fmoe':a, 'mira_innovation':b, 'mira_minus_official':b-a})
            lines.append(f'| {h} | {label} | {a:.7g} | {b:.7g} | {b-a:+.7g} |')
    lines += ['', 'Lower is better. MAPE differences are percentage points. This single-seed comparison uses reconstructed training windows.', '']
    (args.output/'comparison.md').write_text('\n'.join(lines))
    write(args.output/'comparison.json', dict(verified=True, run_id=args.run_id, checkout=args.checkout,
          shared_budget=budget, shared_data_hashes=mira['paired'], test_origins=1086, metrics=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('publish')
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--reservoir', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('--input', type=Path, required=True)
    for child in [p,c]:
        child.add_argument('--output',type=Path,required=True)
        child.add_argument('--run-id',required=True)
        child.add_argument('--checkout',required=True)
    args = parser.parse_args()
    (publish if args.mode == 'publish' else compare)(args)
