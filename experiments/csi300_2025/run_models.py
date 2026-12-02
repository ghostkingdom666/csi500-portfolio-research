"""Task 02: reuse repository solvers and Task 03's evaluation contract."""
from pathlib import Path
import argparse
import json
import sys
import time
import hashlib
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path[:0] = [str(REPO / name) for name in ('task02', 'task03', 'analysis')]
from models import lasso, target
from cross_validation import random_kfold_cv
from portfolio_diagnostics import fit_paper_style, paper_target
from evalcore import (validate_weights, buy_and_hold_nav, rebalanced_nav,
                      performance_metrics, portfolio_log_returns)

parser = argparse.ArgumentParser()
parser.add_argument('--return-basis', choices=('simple', 'log'), default='simple')
basis = parser.parse_args().return_basis
suffix = 'log_returns.csv' if basis == 'log' else 'returns.csv'
data, out = ROOT / 'data', ROOT / ('results_log' if basis == 'log' else 'results')
out.mkdir(exist_ok=True)
train = pd.read_csv(data / f'estimation_{suffix}', index_col='date')
hold = pd.read_csv(data / f'holding_{suffix}', index_col='date')
assert train.columns.equals(hold.columns) and train.index[-1] < hold.index[0]


def evaluate_nav(u, returns, policy):
    entry_date = '2025-03-31'
    if basis == 'simple':
        fn = buy_and_hold_nav if policy == 'buy_hold' else rebalanced_nav
        return fn(u, returns, entry_date)
    g = portfolio_log_returns(u, returns, policy)
    return pd.Series(np.exp(np.r_[0., g.cumsum().to_numpy()]),
                     index=[entry_date, *g.index])


x = train.to_numpy()
began = time.perf_counter()
paper_raw, paper_u, paper_info = fit_paper_style(x, method='quad')
paper_seconds = time.perf_counter() - began
began = time.perf_counter()
cv = random_kfold_cv(x, .04)
y, stats = target(x, .04)
cv_raw, cv_info = lasso(x, y, cv['lambda_value'])
cv_seconds = time.perf_counter() - began
lam = .01 * max(0., float(2 * max(x.T @ y)))
fixed_raw, fixed_info = lasso(x, y, lam)
paper_y, _ = paper_target(x, .04, method='quad')
models = [
    ('paper_style', paper_raw, paper_u, paper_info['lambda_value'], paper_y, paper_seconds),
    ('l1_cv', cv_raw, cv_raw/cv_raw.sum(), cv['lambda_value'], y, cv_seconds),
    ('l1_eta_0.01', fixed_raw, fixed_raw/fixed_raw.sum(), lam, y, fixed_info['seconds']),
    ('equal', np.full(x.shape[1], 1/x.shape[1]), np.full(x.shape[1], 1/x.shape[1]), None, None, 0.)]
weights, metrics, diagnostics, navs = [], [], [], {}
entry = pd.read_csv(data / 'entry_status.csv').set_index('asset_id')
for name, raw, u, penalty, response, seconds in models:
    validate_weights(pd.Series(u, index=train.columns), list(train.columns))
    active = train.columns[u > 1e-8]
    assert entry.loc[active, 'tradestatus'].eq(1).all()
    assert entry.loc[active, 'volume'].gt(0).all()
    check = dict(model_id=name, lambda_value=penalty, seconds=seconds, status='optimal',
                 holdings=len(active), max_weight=float(max(u)),
                 entry_near_limit_assets=entry.loc[active].query('near_limit_screen').index.tolist(),
                 entry_one_price_assets=entry.loc[active].query('one_price_session').index.tolist())
    if response is not None:
        grad = 2*x.T@(x@raw-response)+penalty
        check.update(objective=float(np.sum((response-x@raw)**2)+penalty*raw.sum()),
                     primal=max(0.,float(-raw.min())), dual=max(0.,float(-grad.min())),
                     complementarity=float(max(abs(raw*grad))), target_response=float(response[0]))
        assert max(check['primal'], check['dual'], check['complementarity']) < 1e-7
    diagnostics.append(check)
    for asset, coefficient, invested in zip(train.columns, raw, u):
        weights.append(dict(model_id=name, asset_id=asset, raw_coefficient=coefficient,
                            invested_weight=invested, data_version='csi300_20250331_baostock_v1',
                            return_basis=basis, decision_date='2025-03-31',
                            entry_date='2025-03-31', status='optimal'))
    for policy in ('buy_hold', 'daily_rebalanced'):
        nav = evaluate_nav(u, hold, policy)
        navs[name+'_'+policy] = nav
        metrics.append(dict(model_id=name, return_basis=basis, policy=policy,
                            holdings=len(active), **performance_metrics(nav)))
benchmark = pd.read_csv(data / f'benchmark_{suffix}', index_col='date').loc[hold.index]
nav = evaluate_nav([1.], benchmark, 'buy_hold')
navs['csi300_index'] = nav
metrics.append(dict(model_id='csi300_index', return_basis=basis, policy='reference',
                    holdings=0, **performance_metrics(nav)))
pd.DataFrame(weights).to_csv(out / 'weights.csv', index=False)
pd.DataFrame(metrics).to_csv(out / 'metrics.csv', index=False)
pd.DataFrame(navs).to_csv(out / 'nav.csv', index_label='date')
pd.DataFrame(cv['scores']).to_csv(out / 'cv_scores.csv', index=False)
pd.DataFrame([dict(fold=f['fold'], train_T=f['train_T'], validation_T=f['validation_T'],
                        selected_lambda=f['selected_lambda'], raw_variance=f['raw_variance'],
                        invested_variance=f['invested_variance']) for f in cv['folds']]).to_csv(out / 'cv_folds.csv', index=False)
for filename, obj in [('cv_selection.json', cv), ('paper_selection.json', paper_info), ('diagnostics.json', diagnostics), ('target.json', stats)]:
    (out / filename).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
code_files = [REPO / 'task02' / 'models.py', REPO / 'task02' / 'cross_validation.py',
              REPO / 'task03' / 'evalcore.py', REPO / 'analysis' / 'portfolio_diagnostics.py',
              Path(__file__)]
provenance = dict(return_basis=basis, python=platform.python_version(), packages={p:version(p) for p in ['numpy','scipy','pandas','pyscipopt','baostock']},
                  code_sha256={p.relative_to(REPO).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
                  data_manifest_sha256=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest())
(out/'run_manifest.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(pd.DataFrame(metrics)[['model_id','policy','cumulative_return','max_drawdown']].to_string(index=False))
