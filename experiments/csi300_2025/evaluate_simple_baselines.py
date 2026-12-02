"""任务3 补充：在沪深300 299 股池上重跑四个固定规则基准（旧版本方法）。

方法来自 task03/simple_baselines.py（GMV、波动率倒数、动量Top20、低波动Top20），
参数沿用旧版：k=20、动量 126 日回看并跳过最近 21 日、低波动最近 60 日。
只读 CSI300 冻结数据与估计期收益，输出到 results_task03/，不修改主表。

口径：2025-03-31 收盘建仓、2025-04-01 至 04-30 共 21 个收益日、一次买入持有、零成本。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "task03"))

from evalcore import buy_and_hold_nav, performance_metrics, validate_weights  # noqa: E402
from simple_baselines import (gmv, inverse_volatility, low_volatility_top20,  # noqa: E402
                              momentum_top20)

DATA = HERE / "data"
OUT = HERE / "results_task03"
ENTRY = "2025-03-31"

PARAMS = {
    "gmv": {},
    "inverse_volatility": {},
    "momentum_top20": {"k": 20, "lookback": 126, "skip": 21},
    "low_volatility_top20": {"k": 20, "lookback": 60},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out: Path) -> int:
    est = pd.read_csv(DATA / "estimation_returns.csv", index_col="date")
    hold = pd.read_csv(DATA / "holding_returns.csv", index_col="date")
    entry_status = pd.read_csv(DATA / "entry_status.csv", dtype={"asset_id": str}).set_index("asset_id")
    quality = json.loads((DATA / "quality.json").read_text(encoding="utf-8"))
    ids = list(est.columns)
    if list(hold.columns) != ids:
        raise SystemExit("估计期与持有期列顺序不一致")

    solvers = {
        "gmv": lambda: gmv(est, ids),
        "inverse_volatility": lambda: inverse_volatility(est, ids),
        "momentum_top20": lambda: momentum_top20(est, ids, **PARAMS["momentum_top20"]),
        "low_volatility_top20": lambda: low_volatility_top20(est, ids, **PARAMS["low_volatility_top20"]),
    }

    checks, rows, weight_rows = [], [], []
    navs = {}

    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})

    for model_id, solve in solvers.items():
        w, info = solve()
        add(f"{model_id}:status", info.get("status") == "optimal", info.get("status", "fail"))
        if w is None:
            rows.append(dict(model_id=model_id, status=info.get("status", "fail"),
                             n_assets="", note=info.get("reason", "")))
            continue
        u = validate_weights(w, ids)
        add(f"{model_id}:budget_one", abs(float(u.sum()) - 1.0) <= 1e-8, float(u.sum()))
        add(f"{model_id}:nonnegative", bool((u >= -1e-12).all()), float(u.min()))
        active = [a for a, x in zip(ids, u) if x > 1e-8]
        add(f"{model_id}:entry_tradeable",
            bool((entry_status.loc[active, "tradestatus"].astype(int) == 1).all()
                 and (entry_status.loc[active, "volume"].astype(float) > 0).all()),
            f"n={len(active)}")
        nav = buy_and_hold_nav(u, hold[ids], ENTRY)
        navs[model_id] = nav
        m = performance_metrics(nav)
        signal = info.get("signal", {})
        rows.append(dict(
            model_id=model_id, status=info["status"], n_assets=len(active),
            policy="buy_hold", **m, max_weight=float(u.max()),
            solver=info.get("solver"), seconds=info.get("seconds"),
            objective=info.get("objective"),
            signal_start=signal.get("start", ""), signal_end=signal.get("end", ""),
            signal_days=signal.get("n_days", ""),
            parameters=json.dumps(info.get("parameters", {}), ensure_ascii=False),
            note=info.get("objective_name", ""),
        ))
        for a, x in zip(ids, u):
            weight_rows.append(dict(model_id=model_id, asset_id=a,
                                    invested_weight=float(x), status=info["status"]))

    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "simple_baselines.csv", index=False, encoding="utf-8")
    pd.DataFrame(weight_rows).to_csv(out / "weights_simple_baselines.csv", index=False,
                                     encoding="utf-8")
    lines = [f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']}"
             + (f" :: {c['detail']}" if c["detail"] else "") for c in checks]
    (out / "simple_baselines_checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "task": "task03-csi300-simple-baselines",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_version": quality.get("data_version"),
        "entry_date": ENTRY,
        "n_test_return_days": int(len(hold)),
        "parameters": PARAMS,
        "note": ("四个方法来自 task03/simple_baselines.py 的旧版实现，原用于中证500 100股；"
                 "本文件只在沪深300 299股池上重跑并记录，不并入主比较表。"),
        "inputs": {f: sha256(DATA / f) for f in
                   ("estimation_returns.csv", "holding_returns.csv", "entry_status.csv")},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__},
        "checks_passed": sum(c["passed"] for c in checks),
        "checks_total": len(checks),
        "outputs": {f: sha256(out / f) for f in
                    ("simple_baselines.csv", "weights_simple_baselines.csv",
                     "simple_baselines_checks.txt")},
    }
    (out / "simple_baselines_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(metrics[["model_id", "status", "n_assets", "cumulative_return",
                   "annualized_vol", "max_drawdown"]].to_string(index=False))
    print(f"checks {sum(c['passed'] for c in checks)}/{len(checks)}")
    return 0 if all(c["passed"] for c in checks) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    sys.exit(main(parser.parse_args().output))
