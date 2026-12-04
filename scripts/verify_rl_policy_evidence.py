"""Replay saved RL policies and independently reconcile native Qlib ledgers.

Run from any directory; this script never edits registered run evidence or
trains a model. Saved policy inference is replayed on validation and test
panels, with an independently derived piecewise-linear self-financing solver.
Native account statistics and holdings are recomputed from saved CSV files.
This is not forecaster inference, policy retraining, or native order replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ('score', 'score_rank', 'momentum_5', 'momentum_20',
                   'volatility_20', 'log_volume')
RLPortfolioPolicy = None

SEEDS = (7, 42, 101, 913, 2026)
DTYPES = {key: np.float32 for key in (
    'momentum_5', 'momentum_20', 'log_volume', 'raw_return', 'benchmark_return',
)}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_archived_source(source, expected_sha256):
    """Execute authenticated source bytes without reading or writing bytecode."""
    source = Path(source)
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError('Archived policy source hash differs')
    name = '_mira_authenticated_rl_policy'
    module = ModuleType(name)
    module.__file__ = str(source)
    previous = sys.modules.get(name)
    sys.modules[name] = module  # Dataclasses resolve their module while defining classes.
    try:
        exec(compile(content, str(source), 'exec', dont_inherit=True), module.__dict__)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def close(actual, expected, label, *, atol=1e-10, rtol=1e-10):
    if actual is None or expected is None:
        assert actual is expected, (label, actual, expected)
    else:
        assert np.isclose(actual, expected, atol=atol, rtol=rtol), (label, actual, expected)


def manifests(root, mapping):
    for name, expected in mapping.items():
        path = root / name
        assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), name
        assert sha(path) == expected, str(path)
    return len(mapping)


def panel(path):
    frame = pd.read_csv(path, parse_dates=['datetime', 'entry_date', 'exit_date'],
                        float_precision='round_trip', dtype=DTYPES).set_index(['datetime', 'instrument'])
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    signal = frame.index.get_level_values('datetime')
    assert (signal < frame.entry_date).all() and (frame.entry_date < frame.exit_date).all()
    calendar = frame.groupby(level='datetime')[['entry_date', 'exit_date']].first()
    assert (frame.groupby(level='datetime')[['entry_date', 'exit_date']].nunique() == 1).all().all()
    assert np.array_equal(calendar.index[1:], calendar.entry_date.to_numpy()[:-1])
    assert np.array_equal(calendar.entry_date.to_numpy()[1:], calendar.exit_date.to_numpy()[:-1])
    return frame


def independent_rebalance(previous, target, buy_cost, sell_cost):
    """Solve each linear region directly; do not call the training bisection."""
    symbols = sorted(set(previous) | set(target))
    old = np.array([previous.get(s, 0.0) for s in symbols], dtype=float)
    new = np.array([target.get(s, 0.0) for s in symbols], dtype=float)
    assert np.isfinite(old).all() and np.isfinite(new).all()
    assert (old >= 0).all() and (new >= 0).all()
    assert old.sum() <= 1 + 1e-10 and new.sum() <= 1 + 1e-10
    ratios = np.divide(old, new, out=np.full(len(new), np.inf), where=new > 0)
    cuts = np.unique(np.r_[0.0, ratios[(ratios > 0) & (ratios < 1)], 1.0])
    for left, right in zip(cuts[:-1], cuts[1:]):
        mid = (left + right) / 2
        buy, sell = mid * new > old, mid * new < old
        slope = 1 + buy_cost * new[buy].sum() - sell_cost * new[sell].sum()
        intercept = -buy_cost * old[buy].sum() + sell_cost * old[sell].sum()
        value = (1 - intercept) / slope
        if left - 1e-12 <= value <= right + 1e-12:
            delta = value * new - old
            cost = buy_cost * np.maximum(delta, 0).sum() + sell_cost * np.maximum(-delta, 0).sum()
            residual = abs(value + cost - 1)
            assert residual < 1e-12
            return value, residual
    raise AssertionError('No self-financing linear-region solution')


def replay(policy, frame):
    previous, previous_returns = {}, {}
    equity = 1.0
    budget_error = 0.0
    max_gross = max_weight = 0.0
    rows = []
    for signal, group in frame.groupby(level='datetime', sort=True):
        stocks = group.droplevel('datetime')
        # Deliberately pass no forward returns, entry/exit prices, or stale-reward flags.
        target = policy.target_weights(stocks.loc[:, FEATURE_COLUMNS], previous)
        gross = sum(target.values())
        max_gross = max(max_gross, gross)
        max_weight = max(max_weight, max(target.values(), default=0.0))
        assert len(target) <= policy.config.max_positions
        assert gross <= policy.config.max_gross + 1e-12
        assert max(target.values(), default=0) <= policy.config.max_weight + 1e-12
        growth = 1 + sum(weight * previous_returns[s] for s, weight in previous.items())
        drifted = {s: weight * (1 + previous_returns[s]) / growth for s, weight in previous.items()}
        fraction, residual = independent_rebalance(drifted, target, policy.config.buy_cost,
                                                   policy.config.sell_cost)
        budget_error = max(budget_error, residual)
        realized = stocks.raw_return.to_dict()
        assert np.isfinite(stocks.raw_return).all()
        net = fraction * (1 + sum(weight * realized[s] for s, weight in target.items())) - 1
        equity *= 1 + net
        rows.append((signal, net, float(stocks.benchmark_return.iloc[0])))
        previous, previous_returns = target, realized
    benchmark = float(np.prod([1 + row[2] for row in rows]) - 1)
    return {
        'days': len(rows), 'net_return': equity - 1, 'net_excess_return': equity - 1 - benchmark,
        'maximum_self_financing_residual': budget_error,
        'maximum_target_gross': max_gross, 'maximum_target_stock_weight': max_weight,
    }


def native_audit(root):
    completion = read(root / 'complete.json')
    file_count = manifests(root, completion['files'])
    summary = read(root / 'summary.json')
    report = pd.read_csv(root / 'portfolio_daily.csv', index_col=0, parse_dates=True,
                         float_precision='round_trip')
    exposures = pd.read_csv(root / 'exposure.csv', index_col=0, parse_dates=True,
                            float_precision='round_trip')
    assert report.index.equals(exposures.index)
    initial = completion['identity']['backtest']['account']
    net = report['return'] - report.cost
    wealth = np.r_[1.0, np.cumprod(1 + net)]
    account_error = float(np.max(np.abs(initial * wealth[1:] - report.account)))
    assert account_error < 1e-5
    assert float(np.max(np.abs(exposures.account - report.account))) < 1e-5
    excess = net - report.bench
    std = float(excess.std(ddof=1))
    metrics = {
        'net_return': float(wealth[-1] - 1),
        'benchmark_return': float(np.prod(1 + report.bench) - 1),
        'net_excess_return': float(wealth[-1] - np.prod(1 + report.bench)),
        'maximum_drawdown': float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
        'information_ratio': float(excess.mean() / std * np.sqrt(252)) if std > 0 else None,
        'mean_daily_turnover': float(report.turnover.mean()),
        'total_cost_ratio': float(report.cost.sum()),
        'mean_exposure': float(exposures.gross_exposure.mean()),
        'mean_holdings': float(exposures.holdings.mean()),
    }
    for key, value in metrics.items():
        close(value, summary[key], key)
    try:
        holdings = pd.read_csv(root / 'holdings.csv.gz', parse_dates=['datetime'],
                               float_precision='round_trip')
    except pd.errors.EmptyDataError:
        holdings = pd.DataFrame(columns=['datetime', 'amount', 'price', 'weight'])
    if holdings.empty:
        amounts = weights = pd.Series(0.0, index=report.index)
    else:
        assert (holdings.amount >= 0).all() and (holdings.weight >= 0).all()
        amounts = (holdings.amount * holdings.price).groupby(holdings.datetime).sum().reindex(report.index, fill_value=0)
        weights = holdings.groupby('datetime').weight.sum().reindex(report.index, fill_value=0)
    cash_stock_error = float(np.max(np.abs(exposures.cash + amounts - exposures.account)))
    assert cash_stock_error < 1e-5
    assert np.max(np.abs(weights - exposures.gross_exposure)) < 1e-10
    return {
        'strategy': root.name, 'days': len(report), 'file_hashes_checked': file_count,
        'maximum_account_reconciliation_error': account_error,
        'maximum_cash_plus_holdings_error': cash_stock_error, **metrics,
    }


def audit_model(run_root, model):
    root = run_root / model
    protocol = read(run_root / 'protocol.json')
    completion, result, lock = (read(root / name) for name in ('complete.json', 'result.json', 'selection_lock.json'))
    manifested = manifests(root, completion['files'])
    assert lock['seeds'] == list(SEEDS) and not lock['test_opened_before_lock']
    assert result['model'] == lock['model'] == model
    assert completion['protocol_sha256'] == result['protocol_sha256'] == lock['protocol_sha256'] == protocol['identity_sha256']
    train = [panel(root / f'episodes/{year}/panel.csv.gz') for year in (2019, 2021)]
    validation = panel(root / 'episodes/2023/panel.csv.gz')
    test = panel(root / 'episodes/2025/panel.csv.gz')
    assert max(item.exit_date.max() for item in train) < validation.index.get_level_values('datetime').min()
    assert validation.exit_date.max() < test.index.get_level_values('datetime').min()
    values = np.concatenate([item.loc[:, FEATURE_COLUMNS].to_numpy(float) for item in train])
    center, scale = np.nanmean(values, axis=0), np.maximum(np.nanstd(values, axis=0), 1e-6)
    policies = []
    for seed in SEEDS:
        path = root / f'policies/seed-{seed}'
        manifests(path, lock['policy_hashes'][str(seed)])
        fit, policy = read(path / 'fit.json'), RLPortfolioPolicy.load(path)
        assert policy.seed == fit['seed'] == seed
        assert fit['protocol_sha256'] == protocol['identity_sha256']
        assert vars(policy.config) == protocol['config']['policy']
        assert np.array_equal(policy.center, center) and np.array_equal(policy.scale, scale)
        assert [row['epoch'] for row in fit['history']] == list(range(31))
        best = max(fit['history'], key=lambda row: row['mean_validation_net_excess_return'])
        assert best['epoch'] == fit['selected_epoch'] == policy.metadata['selected_epoch']
        assert policy.metadata['initial_policy_selected'] == (fit['selected_epoch'] == 0)
        valid_replay, test_replay = replay(policy, validation), replay(policy, test)
        close(valid_replay['net_excess_return'], fit['validation_net_excess_return'], 'selected validation', atol=1e-12, rtol=0)
        recorded_test = read(root / f'approximate_test/seed-{seed}/summary.json')
        close(test_replay['net_return'], recorded_test['net_cumulative_return'], 'approximate test', atol=1e-12, rtol=0)
        native = native_audit(root / f'native/rl-seed-{seed}')
        native_identity = read(root / f'native/rl-seed-{seed}/complete.json')['identity']
        assert native_identity['backtest'] == protocol['config']['native_backtest']
        assert native_identity['policy_seed'] == seed and native_identity['model'] == model
        recorded_native = next(row for row in result['rl_policies'] if row['seed'] == seed)
        for key in ('net_return', 'net_excess_return', 'maximum_drawdown', 'information_ratio',
                    'mean_daily_turnover', 'total_cost_ratio', 'mean_exposure', 'mean_holdings'):
            close(native[key], recorded_native[key], 'result ' + key)
        policies.append({
            'seed': seed, 'selected_epoch': fit['selected_epoch'],
            'initial_policy_selected': fit['selected_epoch'] == 0,
            'training_normalizer_exact': True,
            'validation_net_excess_replay_error': valid_replay['net_excess_return'] - fit['validation_net_excess_return'],
            'test_net_return_replay_error': test_replay['net_return'] - recorded_test['net_cumulative_return'],
            'validation': valid_replay, 'approximate_test': test_replay, 'native': native,
        })
    controls = [native_audit(root / f'native/{name}') for name in ('topk_dropout', 'initial_rank_prior')]
    return {'model': model, 'manifested_files_checked': manifested, 'policies': policies, 'controls': controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', '--runs', dest='root', type=Path,
                        default=Path('reports/temporal_rl/20261204/rl'),
                        help='Published or registered RL evidence root')
    parser.add_argument('--output', type=Path, required=True,
                        help='Audit receipt path outside the immutable evidence root')
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    args.root = args.root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.output.is_relative_to(args.root):
        raise ValueError('Audit receipt must be outside the immutable evidence root')
    protocol = read(args.root / 'protocol.json')
    design = {key: value for key, value in protocol.items()
              if key not in {'identity_sha256', 'registered_at_utc'}}
    identity = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert identity == protocol['identity_sha256'], 'Protocol identity does not reproduce'
    source_checks = manifests(args.root / 'source', protocol['source_sha256'])
    policy_source = args.root / 'source/src/financial_ts/rl_portfolio.py'
    module = load_archived_source(policy_source,
                                  protocol['source_sha256']['src/financial_ts/rl_portfolio.py'])
    assert tuple(module.FEATURE_COLUMNS) == FEATURE_COLUMNS
    global RLPortfolioPolicy
    RLPortfolioPolicy = module.RLPortfolioPolicy
    import torch
    torch.set_num_threads(1)
    completed, last_status = {}, None
    while len(completed) < 2:
        for model in ('mixer', 'moe'):
            if model not in completed and (args.root / model / 'complete.json').exists():
                completed[model] = audit_model(args.root, model)
                print(json.dumps({'phase': 'model_audited', 'model': model, 'policies': 5}), flush=True)
        if len(completed) == 2:
            break
        status = {model: {'policies_saved': len(list((args.root / model / 'policies').glob('seed-*/fit.json'))),
                          'native_completed': len(list((args.root / model / 'native').glob('*/complete.json'))),
                          'audited': model in completed} for model in ('mixer', 'moe')}
        if status != last_status:
            print(json.dumps({'phase': 'waiting', 'status': status}), flush=True)
            last_status = status
        if not args.wait:
            raise RuntimeError('Both complete model studies are required for the final audit receipt')
        time.sleep(25)
    receipt = {
        'status': 'completed_verified', 'audited_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': protocol['identity_sha256'], 'source_files_checked': source_checks,
        'replay_script_sha256': sha(__file__), 'policy_count': 10, 'native_portfolio_count': 14,
        'scope': 'Selected policy inference on saved validation and test panels; independent piecewise-linear cost solver; training normalizer replay; saved native account/holdings statistics and manifest checks.',
        'not_replayed': ['Forecaster feature inference', 'Forecaster or policy training', 'Native order generation and fill execution'],
        'dtype_restoration': {key: 'float32' for key in DTYPES},
        'remaining_feature_dtypes': 'float64',
        'replay_tolerances': {
            'selected_validation_and_approximate_test_return_atol': 1e-12,
            'selected_validation_and_approximate_test_return_rtol': 0,
            'training_normalizer': 'exact numpy.array_equal',
            'self_financing_budget_residual': 1e-12,
            'native_summary_atol': 1e-10, 'native_summary_rtol': 1e-10,
            'native_account_cash_holdings_error_currency_units': 1e-5,
            'native_exposure_sum_atol': 1e-10,
        },
        'policy_inference_source': 'Authenticated archived registered source, independent of current repository source',
        'policy_source_sha256': sha(policy_source),
        'models': [completed[model] for model in ('mixer', 'moe')],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'phase': 'audit_complete', 'output': str(args.output), 'policies': 10, 'native_portfolios': 14}), flush=True)


if __name__ == '__main__':
    main()
