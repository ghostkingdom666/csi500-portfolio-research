"""Independent file-based audit, including objective/KKT and NAV reconstruction."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path[:0] = [str(REPO / name) for name in ('task02', 'analysis')]
from models import target, lasso
from portfolio_diagnostics import paper_target

data, out = ROOT / 'data', ROOT / 'results'
manifest = json.loads((data / 'manifest.json').read_text())
assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha for p, sha in manifest.items())
train = pd.read_csv(data / 'estimation_returns.csv', index_col=0)
hold = pd.read_csv(data / 'holding_returns.csv', index_col=0)
assert train.columns.equals(hold.columns)
assert train.index.max() == '2025-03-31' and hold.index.min() == '2025-04-01'
assert train.shape == (423, 299) and hold.shape == (21, 299)


def verify_cv(x, cv):
    """Replay the CV protocol from data, reusing only target and solver primitives."""
    sigma = .04
    seed = 42
    grid = np.linspace(0., 10., 100)
    assert cv['seed'] == seed and cv['n_splits'] == 10 and cv['status'] == 'selected'
    assert cv['target_variance'] == sigma**2
    np.testing.assert_array_equal(cv['lambda_grid'], grid)
    order = np.random.RandomState(seed).permutation(len(x))
    saved = {(s['fold'], s['lambda_value']): s for s in cv['scores']}
    assert len(saved) == len(cv['scores']) == 1000 and len(cv['folds']) == 10
    csv_scores = pd.read_csv(out / 'cv_scores.csv')
    np.testing.assert_array_equal(csv_scores['fold'], [s['fold'] for s in cv['scores']])
    np.testing.assert_allclose(csv_scores['lambda_value'], [s['lambda_value'] for s in cv['scores']],
                               rtol=1e-14, atol=0)
    np.testing.assert_array_equal(csv_scores['status'], [s['status'] for s in cv['scores']])
    for key in ('raw_variance', 'invested_variance', 'variance_error', 'coefficient_sum'):
        np.testing.assert_allclose(csv_scores[key], np.array([s[key] for s in cv['scores']], dtype=float),
                                   atol=1e-12, rtol=1e-8)
    chosen = []
    for number, (fold, val) in enumerate(zip(cv['folds'], np.array_split(order, 10)), 1):
        val = np.sort(val)
        tr = np.setdiff1d(np.arange(len(x)), val)
        assert fold['fold'] == number
        np.testing.assert_array_equal(fold['train_indices'], tr)
        np.testing.assert_array_equal(fold['validation_indices'], val)
        y, _ = target(x[tr], sigma)
        eligible = []
        for lam in grid:
            row = saved[number, lam]
            w, info = lasso(x[tr], y, lam)
            total = float(w.sum())
            raw_variance = float(np.var(x[val] @ w, ddof=1))
            error = abs(raw_variance - sigma**2)
            status = info['status']
            if status == 'optimal' and total <= 1e-12:
                status = 'zero_solution'
            assert row['status'] == status, (number, lam, 'candidate status')
            np.testing.assert_allclose([row['coefficient_sum'], row['raw_variance'], row['variance_error']],
                                       [total, raw_variance, error], atol=1e-12, rtol=1e-8,
                                       err_msg=f'Fold {number}, lambda {lam}: candidate scores')
            if status == 'optimal':
                invested_variance = np.var(x[val] @ (w / total), ddof=1)
                np.testing.assert_allclose(row['invested_variance'], invested_variance,
                                           atol=1e-12, rtol=1e-8)
                eligible.append((error, -lam))
            else:
                assert row['invested_variance'] is None
        lam = -min(eligible)[1]
        assert lam == fold['selected_lambda'], (number, 'selected lambda')
        chosen.append(lam)
    np.testing.assert_allclose(pd.read_csv(out / 'cv_folds.csv')['selected_lambda'], chosen,
                               rtol=1e-14, atol=0)
    result = float(np.mean(chosen))
    assert math.isclose(cv['lambda_value'], result), 'CV final lambda differs from replay'
    return result


x = train.to_numpy()
cv = json.loads((out / 'cv_selection.json').read_text())
cv_lambda = verify_cv(x, cv)
cv_target, _ = target(x, .04)
weights = pd.read_csv(out / 'weights.csv')
metrics = pd.read_csv(out / 'metrics.csv')
navs = pd.read_csv(out / 'nav.csv', index_col=0)
diagnostics = {r['model_id']: r for r in json.loads((out / 'diagnostics.json').read_text())}
assert set(weights.model_id) == {'equal', 'l1_cv', 'l1_eta_0.01', 'paper_style'}
assert not weights.duplicated(['model_id', 'asset_id']).any()
for name, group in weights.groupby('model_id'):
    group = group.set_index('asset_id')
    assert set(group.index) == set(train.columns)
    group = group.loc[train.columns]
    w, u = group.raw_coefficient.to_numpy(), group.invested_weight.to_numpy()
    assert min(w) >= 0 and min(u) >= 0 and abs(sum(u)-1) < 1e-12
    expected = np.where(w > 1e-4, w, 0) if name == 'paper_style' else w
    np.testing.assert_allclose(u, expected / expected.sum(), atol=1e-12)
    d = diagnostics[name]
    if name != 'equal':
        if name == 'l1_cv':
            y, lam = cv_target, cv_lambda
        elif name == 'l1_eta_0.01':
            y, lam = cv_target, .01 * max(0., float(2 * max(x.T @ cv_target)))
        else:
            y, _ = paper_target(x, .04, method='quad')
            lam = json.loads((out / 'paper_selection.json').read_text())['lambda_value']
        assert math.isclose(d['lambda_value'], lam), f'{name}: lambda differs from diagnostics'
        assert math.isclose(d['target_response'], y[0]), f'{name}: target differs from diagnostics'
        residual = x @ w - y
        g = 2 * x.T @ residual + lam
        assert min(g) > -1e-7 and max(abs(g*w)) < 1e-7
        assert abs(residual@residual + lam*sum(w)-d['objective']) < 1e-8
    for policy in ('buy_hold', 'daily_rebalanced'):
        values = [1.]
        growth = [1.] * len(u)
        for returns in hold.to_numpy().tolist():
            if policy == 'buy_hold':
                growth = [a*(1+b) for a,b in zip(growth, returns)]
                values.append(sum(a*b for a,b in zip(growth, u)))
            else:
                values.append(values[-1]*(1+sum(a*b for a,b in zip(returns, u))))
        np.testing.assert_allclose(values, navs[name+'_'+policy], atol=1e-12)
        record = metrics.loc[metrics.model_id.eq(name) & metrics.policy.eq(policy)].iloc[0]
        assert abs(values[-1]-1-record.cumulative_return) < 1e-12
        drawdown = min(value/max(values[:i+1])-1 for i,value in enumerate(values))
        assert abs(drawdown-record.max_drawdown) < 1e-12
report = dict(status='passed', frozen_files=len(manifest), model_weight_budgets=4,
              kkt_objectives=3, nav_reconstructions=8, independent_return_and_drawdown_checks=8,
              cv_folds=10, cv_candidates_recomputed=1000, cv_lambda=cv_lambda,
              cv_lambda_bound_to_final_kkt='passed', date_boundary='passed', label_alignment='passed')
(out / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
