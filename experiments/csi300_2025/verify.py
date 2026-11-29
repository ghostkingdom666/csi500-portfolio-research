"""Independent file-based audit, including objective/KKT and NAV reconstruction."""
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
data, out = ROOT / 'data', ROOT / 'results'
manifest = json.loads((data / 'manifest.json').read_text())
assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha for p, sha in manifest.items())
train = pd.read_csv(data / 'estimation_returns.csv', index_col=0)
hold = pd.read_csv(data / 'holding_returns.csv', index_col=0)
assert train.columns.equals(hold.columns)
assert train.index.max() == '2025-03-31' and hold.index.min() == '2025-04-01'
assert train.shape == (423, 299) and hold.shape == (21, 299)
weights = pd.read_csv(out / 'weights.csv')
metrics = pd.read_csv(out / 'metrics.csv')
navs = pd.read_csv(out / 'nav.csv', index_col=0)
diagnostics = {r['model_id']: r for r in json.loads((out / 'diagnostics.json').read_text())}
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
        residual = train.to_numpy() @ w - d['target_response']
        g = 2 * train.to_numpy().T @ residual + d['lambda_value']
        assert min(g) > -1e-7 and max(abs(g*w)) < 1e-7
        assert abs(residual@residual + d['lambda_value']*sum(w)-d['objective']) < 1e-8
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
cv = json.loads((out / 'cv_selection.json').read_text())
validation_ids = []
for fold in cv['folds']:
    tr, va = fold['train_indices'], fold['validation_indices']
    assert set(tr).isdisjoint(va) and set(tr+va) == set(range(423))
    assert len(tr) > 299+2
    candidates = [s for s in cv['scores'] if s['fold']==fold['fold'] and s['status']=='optimal']
    best = min(candidates, key=lambda s:(s['variance_error'], -s['lambda_value']))
    assert best['lambda_value'] == fold['selected_lambda']
    validation_ids.extend(va)
assert sorted(validation_ids) == list(range(423))
assert len(cv['scores']) == 1000
assert math.isclose(cv['lambda_value'], sum(f['selected_lambda'] for f in cv['folds'])/10)
report = dict(status='passed', frozen_files=len(manifest), model_weight_budgets=4,
              kkt_objectives=3, nav_reconstructions=8, independent_return_and_drawdown_checks=8,
              cv_folds=10, cv_candidates=1000, date_boundary='passed', label_alignment='passed')
(out / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
