"""Add raw OHLC, turnover and listing metadata to the frozen adjusted snapshot."""
from pathlib import Path
import datetime
import json
import time
import baostock as bs
import pandas as pd

ROOT = Path(__file__).resolve().parent
raw = ROOT / 'raw'
(raw / 'unadjusted').mkdir(exist_ok=True)

def query(call):
    for attempt in range(3):
        result = call()
        if result.error_code == '0':
            rows = []
            while result.next():
                rows.append(result.get_row_data())
            if result.error_code != '0':
                raise RuntimeError(result.error_msg)
            return pd.DataFrame(rows, columns=result.fields)
        if attempt == 2:
            raise RuntimeError(result.error_msg)
        time.sleep(1)

assert bs.login().error_code == '0'
try:
    members = pd.read_csv(raw / 'members.csv')
    basic = query(lambda: bs.query_stock_basic())
    basic[basic.code.isin(members.code)].to_csv(raw / 'stock_basic.csv', index=False)
    for index, code in enumerate(members.code, 1):
        path = raw / 'unadjusted' / f'{code}.csv'
        if not path.exists():
            frame = query(lambda: bs.query_history_k_data_plus(
                code, 'date,code,open,high,low,close,preclose,volume,amount,pctChg,tradestatus,isST',
                start_date='2023-06-30', end_date='2025-04-30', frequency='d', adjustflag='3'))
            assert not frame.empty
            frame.to_csv(path, index=False)
        if index % 50 == 0:
            print(f'{index}/300 raw price histories', flush=True)
    (raw / 'acquisition.json').write_text(json.dumps(dict(
        source='BaoStock', version=bs.__version__, acquired_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        start='2023-06-30', end='2025-04-30', adjusted_flag='1', raw_flag='3',
        snapshot_date='2025-03-31'), indent=2), encoding='utf-8')
finally:
    bs.logout()
