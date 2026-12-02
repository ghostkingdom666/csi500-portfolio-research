"""Render offline SVG charts for the frozen CSI 300 data snapshot."""
from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = ROOT / "raw"
OUT = ROOT / "visualizations"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value: float) -> str:
    return f"{value:.5g}"


def svg_start(title: str, subtitle: str, width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif;fill:#253247}.grid{stroke:#e7ebf0;stroke-width:1}.axis{stroke:#65748b;stroke-width:1.2}.muted{fill:#667085;font-size:12px}.title{font-size:21px;font-weight:700}.subtitle{fill:#667085;font-size:13px}</style>',
        f'<text class="title" x="76" y="36">{html.escape(title)}</text>',
        f'<text class="subtitle" x="76" y="59">{html.escape(subtitle)}</text>',
    ]


def axes(lines: list[str], x: float, y: float, w: float, h: float,
         y_min: float, y_max: float, y_ticks: list[float], x_labels: list[tuple[float, str]],
         y_suffix: str = "") -> None:
    for tick in y_ticks:
        py = y + h * (y_max - tick) / (y_max - y_min)
        lines.append(f'<line class="grid" x1="{x}" y1="{py:.2f}" x2="{x+w}" y2="{py:.2f}"/>')
        lines.append(f'<text class="muted" text-anchor="end" x="{x-10}" y="{py+4:.2f}">{html.escape(fmt(tick)+y_suffix)}</text>')
    lines.extend([f'<line class="axis" x1="{x}" y1="{y+h}" x2="{x+w}" y2="{y+h}"/>',
                  f'<line class="axis" x1="{x}" y1="{y}" x2="{x}" y2="{y+h}"/>'])
    for px, label in x_labels:
        lines.append(f'<line class="grid" x1="{px:.2f}" y1="{y}" x2="{px:.2f}" y2="{y+h}" opacity=".45"/>')
        lines.append(f'<text class="muted" text-anchor="middle" x="{px:.2f}" y="{y+h+23}">{html.escape(label)}</text>')


def date_ticks(dates: list[str], x: float, w: float, count: int = 6) -> list[tuple[float, str]]:
    ids = sorted(set(round(i * (len(dates) - 1) / (count - 1)) for i in range(count)))
    return [(x + w * i / max(1, len(dates) - 1), dates[i][:7]) for i in ids]


def render_ohlc(code: str) -> Path:
    rows = [r for r in read_rows(RAW / "unadjusted" / f"{code}.csv")
            if r["tradestatus"] == "1"]
    if not rows:
        raise ValueError(f"No trading bars for {code}")
    dates = [r["date"] for r in rows]
    vals = [float(r[k]) for r in rows for k in ("open", "high", "low", "close")]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.06 or hi * 0.01
    lo -= pad
    hi += pad
    W, H, x, y, w, h = 1500, 620, 82, 94, 1380, 450
    ticks = [lo + (hi - lo) * i / 5 for i in range(6)]
    lines = svg_start(f"{code} OHLC 日K", "未复权日线；红涨绿跌；停牌日期不绘制K线", W, H)
    axes(lines, x, y, w, h, lo, hi, ticks, date_ticks(dates, x, w), " 元")
    step = w / len(rows)
    body_w = max(1.0, min(5.5, step * 0.68))
    for i, row in enumerate(rows):
        px = x + (i + 0.5) * step
        op, high, low, close = (float(row[k]) for k in ("open", "high", "low", "close"))
        color = "#d84a4a" if close >= op else "#159570"
        py_h = y + h * (hi - high) / (hi - lo)
        py_l = y + h * (hi - low) / (hi - lo)
        py_o = y + h * (hi - op) / (hi - lo)
        py_c = y + h * (hi - close) / (hi - lo)
        lines.append(f'<line x1="{px:.2f}" y1="{py_h:.2f}" x2="{px:.2f}" y2="{py_l:.2f}" stroke="{color}" stroke-width="1"/>')
        top, bottom = min(py_o, py_c), max(py_o, py_c)
        lines.append(f'<rect x="{px-body_w/2:.2f}" y="{top:.2f}" width="{body_w:.2f}" height="{max(1,bottom-top):.2f}" fill="{color}" stroke="{color}"/>')
    lines.append('</svg>')
    path = OUT / f"ohlc_{code.replace('.', '_')}.svg"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def render_line() -> Path:
    rows = read_rows(DATA / "benchmark_log_returns.csv")
    dates = [r["date"] for r in rows]
    vals = [float(r["000300.SH"]) for r in rows if r["000300.SH"]]
    if len(vals) != len(rows):
        raise ValueError("Benchmark log return series contains missing values")
    extent = max(abs(min(vals)), abs(max(vals)))
    bound = math.ceil(extent * 1000) / 1000
    W, H, x, y, w, h = 1500, 580, 82, 95, 1380, 410
    tick_n = 6
    ticks = [-bound + 2 * bound * i / (tick_n - 1) for i in range(tick_n)]
    lines = svg_start("沪深300指数对数收益率", "日频 ln(Pt / Pt-1)，小数；后复权收盘价；零线为基准", W, H)
    axes(lines, x, y, w, h, -bound, bound, ticks, date_ticks(dates, x, w), "")
    pts = []
    for i, value in enumerate(vals):
        px = x + w * i / max(1, len(vals) - 1)
        py = y + h * (bound - value) / (2 * bound)
        pts.append(f"{px:.2f},{py:.2f}")
    zero_y = y + h / 2
    lines.append(f'<line x1="{x}" y1="{zero_y}" x2="{x+w}" y2="{zero_y}" stroke="#8b95a5" stroke-dasharray="5 5"/>')
    lines.append(f'<polyline fill="none" stroke="#276ef1" stroke-width="1.7" points="{" ".join(pts)}"/>')
    lines.append('</svg>')
    path = OUT / "benchmark_log_returns_line.svg"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def render_histogram() -> Path:
    asset_rows = read_rows(DATA / "assets.csv")
    selected = [r["asset_id"] for r in asset_rows if r["selected"].lower() == "true"]
    rows = read_rows(DATA / "log_returns_wide.csv")
    values = [float(row[asset]) for row in rows for asset in selected if row.get(asset, "")]
    if not values:
        raise ValueError("No selected-pool log returns found")
    lo, hi = min(values), max(values)
    bins = 80
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in values:
        idx = min(bins - 1, int((value - lo) / width))
        counts[idx] += 1
    W, H, x, y, w, h = 1500, 580, 92, 95, 1360, 410
    peak = max(counts)
    y_max = peak * 1.08
    tick_n = 5
    y_ticks = [y_max * i / (tick_n - 1) for i in range(tick_n)]
    x_labels = [(x + w * i / 4, fmt(lo + (hi - lo) * i / 4)) for i in range(5)]
    lines = svg_start("研究子集日对数收益率分布", f"{len(selected)}只合格股票；{len(values):,}个资产-交易日观测；{bins}个等宽区间", W, H)
    axes(lines, x, y, w, h, 0, y_max, y_ticks, x_labels, "")
    bw = w / bins
    for i, count in enumerate(counts):
        bh = h * count / y_max
        px = x + i * bw
        py = y + h - bh
        lines.append(f'<rect x="{px:.2f}" y="{py:.2f}" width="{max(0.5,bw-1):.2f}" height="{bh:.2f}" fill="#70a4f8"/>')
    lines.append('</svg>')
    path = OUT / "selected_pool_log_return_histogram.svg"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", default="sh.600000", help="BaoStock code for the example OHLC chart (default: sh.600000)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [render_ohlc(args.asset), render_line(), render_histogram()]
    cards = "\n".join(f'<section><h2>{html.escape(p.stem)}</h2><img src="{p.name}" alt="{html.escape(p.stem)}"></section>' for p in paths)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>沪深300数据可视化</title>
<style>body{{font-family:Arial,"Microsoft YaHei",sans-serif;max-width:1600px;margin:32px auto;padding:0 20px;color:#253247}}img{{width:100%;height:auto;border:1px solid #e7ebf0}}section{{margin:28px 0}}h1{{margin-bottom:6px}}.note{{color:#667085}}</style>
<h1>沪深300冻结数据可视化</h1><p class="note">数据窗口：2023-07-03 至 2025-04-30。OHLC示例为{html.escape(args.asset)}未复权价格；收益图为沪深300指数后复权日对数收益率；分布为299只研究子集在全窗口的资产-日对数收益率。</p>{cards}</html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("\n".join(str(p.relative_to(ROOT)) for p in [*paths, OUT / "index.html"]))


if __name__ == "__main__":
    main()
