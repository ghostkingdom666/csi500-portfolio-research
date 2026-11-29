"""Compare April raw price endpoints against retained independent Tencent responses."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
evidence = ROOT.parents[1] / 'analysis' / 'paper_evidence'
rows = []
for path in sorted(evidence.glob('tencent-*-raw.json')):
    symbol = path.name.split('-')[1]
    source = ROOT / 'raw' / 'unadjusted' / f'{symbol[:2]}.{symbol[2:]}.csv'
    if not source.exists():
        continue
    raw = pd.read_csv(source, index_col='date')
    response = json.loads(path.read_text(encoding='utf-8'))
    prices = {r[0]: float(r[2]) for r in response['data'][symbol]['day']}
    for date in ['2025-03-31', '2025-04-30']:
        delta = float(raw.loc[date, 'close']) - prices[date]
        rows.append(dict(symbol=symbol, date=date, baostock_close=float(raw.loc[date,'close']),
                         tencent_close=prices[date], absolute_difference=abs(delta)))
result = pd.DataFrame(rows)
assert len(result) >= 6
result.to_csv(ROOT / 'results' / 'source_crosscheck.csv', index=False)
print(result.to_string(index=False))
print('max raw close difference', result.absolute_difference.max())
