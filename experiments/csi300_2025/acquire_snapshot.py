"""Download a fresh primary snapshot into a new directory supplied by the caller."""
import argparse
import datetime
import json
from pathlib import Path
import baostock as bs
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
(args.output / 'adjusted').mkdir()

def frame(result):
    if result.error_code != '0':
        raise RuntimeError(result.error_msg)
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code != '0':
        raise RuntimeError(result.error_msg)
    return pd.DataFrame(rows, columns=result.fields)

assert bs.login().error_code == '0'
try:
    members = frame(bs.query_hs300_stocks(date='2025-03-31'))
    assert len(members) == members.code.nunique() == 300
    members.to_csv(args.output / 'members.csv', index=False, encoding='utf-8-sig')
    frame(bs.query_trade_dates(start_date='2023-06-30', end_date='2025-04-30')).to_csv(args.output / 'calendar.csv', index=False)
    for code in [*members.code, 'sh.000300']:
        bars = frame(bs.query_history_k_data_plus(code, 'date,code,close,tradestatus,pctChg',
                     start_date='2023-06-30', end_date='2025-04-30', frequency='d', adjustflag='1'))
        assert not bars.empty
        bars.to_csv(args.output / 'adjusted' / f'{code}.csv', index=False)
    (args.output / 'request.json').write_text(json.dumps(dict(source='BaoStock', version=bs.__version__,
        retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), adjustflag='1',
        start='2023-06-30', end='2025-04-30', membership='2025-03-31'), indent=2), encoding='utf-8')
finally:
    bs.logout()
