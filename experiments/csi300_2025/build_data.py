"""Task 01: deterministically build and audit the frozen CSI 300 input."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
raw, out = ROOT / 'raw', ROOT / 'data'
out.mkdir(exist_ok=True)
members = pd.read_csv(raw / 'members.csv')
calendar = pd.read_csv(raw / 'calendar.csv')
dates = pd.Index(calendar.loc[calendar.is_trading_day.eq(1), 'calendar_date'], name='date')
assert len(members) == members.code.nunique() == 300
assert members.updateDate.eq('2025-03-31').all()
assert dates.is_unique and dates.is_monotonic_increasing
basic = pd.read_csv(raw / 'stock_basic.csv').set_index('code')
panels, prices, quality = {}, [], []
for code in sorted([*members.code, 'sh.000300']):
    adj = pd.read_csv(raw / 'adjusted' / f'{code}.csv')
    assert adj.code.eq(code).all() and adj.date.is_unique and adj.date.isin(dates).all()
    assert adj.close.gt(0).all() and np.isfinite(adj.close).all()
    panels[code] = adj.set_index('date').close.reindex(dates)
    if code == 'sh.000300':
        continue
    bars = pd.read_csv(raw / 'unadjusted' / f'{code}.csv')
    assert bars.code.eq(code).all() and bars.date.is_unique
    assert set(bars.date) == set(adj.date)
    assert bars.tradestatus.isin([0, 1]).all()
    assert bars.close.gt(0).all()
    trading = bars.tradestatus.eq(1)
    assert bars.loc[trading, ['volume', 'amount']].ge(0).all().all()
    assert bars.loc[trading, 'high'].ge(bars.loc[trading, ['open', 'close', 'low']].max(axis=1)).all()
    assert bars.loc[trading, 'low'].le(bars.loc[trading, ['open', 'close', 'high']].min(axis=1)).all()
    merged = bars.merge(adj[['date', 'close']], on='date', validate='one_to_one', suffixes=('_raw', '_adj'))
    merged['asset_id'] = code[3:] + '.' + code[:2].upper()
    merged['adjustment_ratio'] = merged.close_adj / merged.close_raw
    merged['one_price_session'] = trading.to_numpy() & merged.high.eq(merged.low) & merged.volume.gt(0)
    limit = np.where(merged.isST.eq(1), 5., 10.)
    if code.startswith(('sz.30', 'sh.68')):
        limit = np.full(len(merged), 20.)
    merged['near_limit_screen'] = merged.pctChg.abs().ge(limit - .2)
    prices.append(merged)
    missing = dates.difference(adj.date)
    quality.append(dict(code=code, asset_id=merged.asset_id.iloc[0], missing_price_days=len(missing),
                        ipo_date=basic.loc[code, 'ipoDate'], suspended_rows=int((~trading).sum()),
                        prelisting_missing_days=int(sum(missing < basic.loc[code, 'ipoDate']))))

panel = pd.DataFrame(panels)
returns = panel.pct_change(fill_method=None).iloc[1:]
returns.columns = [c[3:] + '.' + c[:2].upper() for c in returns.columns]
log_returns = np.log(panel / panel.shift(1)).iloc[1:]
log_returns.columns = [c[3:] + '.' + c[:2].upper() for c in log_returns.columns]
assert log_returns.index.equals(returns.index)
assert log_returns.columns.equals(returns.columns)
assert np.isfinite(log_returns.stack().to_numpy(dtype=float)).all()
train = returns.loc[:'2025-03-31'].drop(columns='000300.SH')
keep = train.columns[train.notna().all()]
hold = returns.loc['2025-04-01':, keep]
log_train = log_returns.loc[:'2025-03-31'].drop(columns='000300.SH')[keep]
log_hold = log_returns.loc['2025-04-01':, keep]
assert train.shape[0] == 423 and hold.shape == (21, 299)
assert np.isfinite(train[keep]).all().all() and np.isfinite(hold).all().all()
assert (train[keep] > -1).all().all() and (hold > -1).all().all()
assert log_train.index.equals(train.index) and log_train.columns.equals(train[keep].columns)
assert log_hold.index.equals(hold.index) and log_hold.columns.equals(hold.columns)
assets = members.merge(pd.DataFrame(quality), on='code', validate='one_to_one')
assets['selected'] = assets.asset_id.isin(keep)
assets['reason'] = np.where(assets.selected, 'complete_estimation_history', 'incomplete_estimation_history')
long = pd.concat(prices, ignore_index=True)
long['selected'] = long.asset_id.isin(keep)
long['period'] = np.where(long.date.le('2025-03-31'), 'estimation', 'holding')
long.to_csv(out / 'prices_long.csv', index=False)
assets.to_csv(out / 'assets.csv', index=False, encoding='utf-8-sig')
train[keep].to_csv(out / 'estimation_returns.csv')
hold.to_csv(out / 'holding_returns.csv')
returns[['000300.SH']].to_csv(out / 'benchmark_returns.csv')
log_returns.drop(columns='000300.SH').to_csv(out / 'log_returns_wide.csv')
log_train.to_csv(out / 'estimation_log_returns.csv')
log_hold.to_csv(out / 'holding_log_returns.csv')
log_returns[['000300.SH']].to_csv(out / 'benchmark_log_returns.csv')
exceptions = long.loc[long.tradestatus.eq(0) | long.near_limit_screen | long.one_price_session]
exceptions.to_csv(out / 'status_exceptions.csv', index=False)
entry = long.loc[long.date.eq('2025-03-31')].copy()
entry.to_csv(out / 'entry_status.csv', index=False)
report = dict(data_version='csi300_20250331_baostock_v1', candidate_count=300, selected_count=len(keep),
              estimation_T=423, holding_T=21, decision_date='2025-03-31', entry_date='2025-03-31',
              test_start='2025-04-01', test_end='2025-04-30', estimation_start='2023-07-03',
              duplicate_keys=0, missing_selected_estimation=0, missing_selected_holding=0,
              excluded_assets=assets.loc[~assets.selected, ['asset_id', 'ipo_date', 'reason', 'missing_price_days']].to_dict('records'),
              suspended_rows=int(long.tradestatus.eq(0).sum()),
              entry_selected_suspensions=int((entry.selected & entry.tradestatus.eq(0)).sum()),
              entry_selected_near_limit=int((entry.selected & entry.near_limit_screen).sum()),
              limit_screen='ST 5%, main board 10%, STAR/ChiNext 20%; abs(pctChg) within 0.2 percentage points of limit, for review only',
              returns='back-adjusted close pct_change, decimal; no fill or winsorization',
              log_returns='natural log(back-adjusted close_t / back-adjusted close_t-1), decimal; no fill or winsorization',
              log_return_files=['log_returns_wide.csv', 'estimation_log_returns.csv',
                                'holding_log_returns.csv', 'benchmark_log_returns.csv'],
              model_input_return_basis='simple returns; log-return files are parallel derived data and do not alter frozen model inputs',
              entry_assumption='closing-price valuation on estimation cutoff, zero cost, no execution latency simulation')
(out / 'quality.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in (raw, out) for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
