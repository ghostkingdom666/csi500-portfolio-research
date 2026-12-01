"""Build supplementary log-return matrices from the frozen adjusted-price snapshot.

Uses only the Python standard library so this narrow data rebuild also works
offline without the modelling dependencies installed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_matrix(path: Path, columns: list[str], rows: list[tuple[str, list[str]]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["date", *columns])
        for date, values in rows:
            writer.writerow([date, *values])


members = read_csv(RAW / "members.csv")
calendar = [r["calendar_date"] for r in read_csv(RAW / "calendar.csv")
            if r["is_trading_day"] == "1"]
assert len(members) == 300 and len(calendar) >= 2
assert calendar == sorted(set(calendar))
assets = [r["code"][3:] + "." + r["code"][:2].upper() for r in members]
assert len(assets) == len(set(assets))

# Include the day before the study period as the first price anchor, then emit
# returns for every following official session without filling absent prices.
price_dates = calendar
study_dates = calendar[1:]
prices: dict[str, dict[str, float]] = {}
for code in [r["code"] for r in members] + ["sh.000300"]:
    rows = read_csv(RAW / "adjusted" / f"{code}.csv")
    prices[code] = {r["date"]: float(r["close"]) for r in rows}
    assert len(prices[code]) == len(rows)
    assert all(math.isfinite(p) and p > 0 for p in prices[code].values())

log_by_asset: dict[str, list[str]] = {}
for member, asset in zip(members, assets):
    series = prices[member["code"]]
    values: list[str] = []
    for pos, date in enumerate(study_dates, start=1):
        previous_date = price_dates[pos - 1]
        current = series.get(date)
        previous = series.get(previous_date)
        values.append("" if current is None or previous is None
                      else repr(math.log(current / previous)))
    log_by_asset[asset] = values

benchmark = prices["sh.000300"]
benchmark_values: list[str] = []
for pos, date in enumerate(study_dates, start=1):
    current = benchmark.get(date)
    previous = benchmark.get(price_dates[pos - 1])
    benchmark_values.append("" if current is None or previous is None
                             else repr(math.log(current / previous)))

wide_rows = [(date, [log_by_asset[a][i] for a in assets])
             for i, date in enumerate(study_dates)]
write_matrix(OUT / "log_returns_wide.csv", assets, wide_rows)

with (OUT / "estimation_returns.csv").open("r", encoding="utf-8-sig", newline="") as f:
    estimation_assets = next(csv.reader(f))[1:]
with (OUT / "holding_returns.csv").open("r", encoding="utf-8-sig", newline="") as f:
    holding_assets = next(csv.reader(f))[1:]
assert estimation_assets == holding_assets
assert set(estimation_assets).issubset(log_by_asset)

estimation_rows = [(date, [log_by_asset[a][i] for a in estimation_assets])
                   for i, date in enumerate(study_dates) if date <= "2025-03-31"]
holding_rows = [(date, [log_by_asset[a][i] for a in holding_assets])
                for i, date in enumerate(study_dates) if date >= "2025-04-01"]
benchmark_rows = [(date, [benchmark_values[i]]) for i, date in enumerate(study_dates)]
assert len(estimation_rows) == 423 and len(holding_rows) == 21
write_matrix(OUT / "estimation_log_returns.csv", estimation_assets, estimation_rows)
write_matrix(OUT / "holding_log_returns.csv", holding_assets, holding_rows)
write_matrix(OUT / "benchmark_log_returns.csv", ["000300.SH"], benchmark_rows)

quality_path = OUT / "quality.json"
quality = json.loads(quality_path.read_text(encoding="utf-8"))
quality.update({
    "log_returns": "natural log(adjusted_close_t / adjusted_close_t_minus_1), decimal; no fill or winsorization",
    "log_return_files": ["log_returns_wide.csv", "estimation_log_returns.csv",
                         "holding_log_returns.csv", "benchmark_log_returns.csv"],
    "model_input_return_basis": "simple returns; log-return files are parallel derived data and do not alter frozen model inputs",
})
quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

manifest = {}
for folder in (RAW, OUT):
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"wrote log-return matrices: full={len(wide_rows)}x{len(assets)}, "
      f"estimation={len(estimation_rows)}x{len(estimation_assets)}, "
      f"holding={len(holding_rows)}x{len(holding_assets)}")
