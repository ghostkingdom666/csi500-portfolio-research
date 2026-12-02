"""任务3：沪深300同期实验的公共评价与四类基准。

读取 experiments/csi300_2025/data 与 results/weights.csv，复用仓库 task03 的
evalcore 与 benchmarks，输出到 experiments/csi300_2025/results_task03/。

口径：2025-03-31 收盘建仓（V0=1），2025-04-01 至 2025-04-30 共 21 个收益日，
一次建仓持有、零成本、rf=0、D=252。参数只用估计期（2023-07-03 至 2025-03-31，
423×299）统计确定；检验期结果在本分支已公开，故为有日期的回溯设定，不称事前登记。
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

from benchmarks import (cvar_portfolio, mean_variance,  # noqa: E402
                        var_heuristic)
from evalcore import (buy_and_hold_nav, performance_metrics,  # noqa: E402
                      validate_weights)

DATA = HERE / "data"
TASK02 = HERE / "results"
OUT = HERE / "results_task03"

ENTRY = "2025-03-31"
MODEL_ORDER = ["paper_style", "l1_cv", "l1_eta_0.01", "equal"]
ROLES = {"paper_style": "main", "l1_cv": "implementation_comparison",
         "l1_eta_0.01": "sensitivity", "equal": "baseline",
         "mv": "main", "cvar_a95": "main", "var_a95_s0": "main"}

PROTOCOL = {
    "data_version": "csi300_20250331_baostock_v1",
    "evaluation": {
        "v0": 1.0, "D": 252, "rf": 0.0, "ddof": 1,
        "entry": "2025-03-31 收盘建仓",
        "first_return": "2025-04-01 起收盘到收盘",
        "holding": "一次建仓持有，权重随价格漂移",
        "cost": "零成本，未模拟费用与冲击",
    },
    "benchmarks": {
        "equal": {"role": "main"},
        "mv": {"sigma_max_daily": 0.02, "role": "main"},
        "cvar": [{"alpha": 0.95, "loss_max": 0.017, "role": "main"}],
        "var_heuristic": {"alpha": 0.95, "loss_max": 0.017, "budget": 3000,
                          "seeds": [0, 1, 2], "warm_start": ["cvar_a95"],
                          "role": "seed 0 主情景，三个种子全部保留"},
    },
    "parameter_basis": {
        "estimation": "2023-07-03..2025-03-31, 423x299",
        "equal_daily_sd": 0.012431, "equal_ann_vol": 0.1973,
        "equal_var95": 0.016165, "equal_cvar95": 0.023860,
        "min_variance_vol": 0.006647,
        "note": ("sigma_max=0.02 约为等权日波动的 1.61 倍；loss_max=0.017 约为等权 "
                 "CVaR95 的 0.71 倍。alpha=0.99 未采用：T(1-alpha)=4.23 个尾部样本。"
                 "参数只读估计期；检验期结果已公开，故为回溯设定，不称事前登记。"),
    },
    "var_note": ("VaR 候选含等权、299 个单资产顶点、CVaR95 解与 Dirichlet(1) 随机点。"
                 "由于 CVaR>=VaR，CVaR 解同时满足 VaR 限额且在候选中估计期均值最高，"
                 "三个种子都会选中它，VaR 行与 CVaR 行相同；这是启发式退化，"
                 "不代表两个问题的全局解相同。"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add(checks, name, ok, detail=""):
    checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})


def load_inputs(task02):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    quality = json.loads((DATA / "quality.json").read_text(encoding="utf-8"))
    est = pd.read_csv(DATA / "estimation_returns.csv", index_col="date")
    hold = pd.read_csv(DATA / "holding_returns.csv", index_col="date")
    bench = pd.read_csv(DATA / "benchmark_returns.csv", index_col="date")
    entry = pd.read_csv(DATA / "entry_status.csv", dtype={"asset_id": str})
    weights = pd.read_csv(task02 / "weights.csv", dtype={"asset_id": str})
    t2_metrics = pd.read_csv(task02 / "metrics.csv")
    t2_nav = pd.read_csv(task02 / "nav.csv", index_col="date")
    diagnostics = json.loads((task02 / "diagnostics.json").read_text(encoding="utf-8"))
    return dict(manifest=manifest, quality=quality, est=est, hold=hold,
                bench=bench, entry=entry, weights=weights,
                t2_metrics=t2_metrics, t2_nav=t2_nav, diagnostics=diagnostics)


def check_inputs(inputs, checks):
    est, hold, bench = inputs["est"], inputs["hold"], inputs["bench"]
    entry, weights = inputs["entry"], inputs["weights"]
    manifest = inputs["manifest"]
    for name in ("estimation_returns.csv", "holding_returns.csv",
                 "benchmark_returns.csv", "entry_status.csv"):
        key = f"data/{name}"
        path = DATA / name
        expect = manifest.get(key)
        actual = sha256(path)
        add(checks, f"sha256:{name}", expect == actual, "" if expect == actual else "mismatch")
    add(checks, "labels_estimation_holding_equal",
        list(est.columns) == list(hold.columns), f"N={est.shape[1]}")
    add(checks, "estimation_T_423", len(est) == 423, len(est))
    add(checks, "holding_days_21", len(hold) == 21, len(hold))
    add(checks, "entry_date_2025-03-31", ENTRY == "2025-03-31", ENTRY)
    add(checks, "first_holding_return_2025-04-01",
        hold.index[0] == "2025-04-01", hold.index[0])
    add(checks, "last_holding_return_2025-04-30",
        hold.index[-1] == "2025-04-30", hold.index[-1])
    for model in MODEL_ORDER:
        sub = weights[weights.model_id == model]
        status = set(sub["status"]) if len(sub) else set()
        add(checks, f"{model}:status_present", bool(status) and "" not in status, status)
        if status != {"optimal"}:
            # 上游失败/不可行模型：保留原状态，不做权重校验，也不阻断其他模型。
            continue
        w = sub.set_index("asset_id")["invested_weight"]
        add(checks, f"{model}:budget_one", abs(float(w.sum()) - 1.0) <= 1e-8,
            float(w.sum()))
        add(checks, f"{model}:nonnegative", bool((w >= -1e-12).all()), float(w.min()))


def evaluate_model(model, u, hold, ctx):
    nav = buy_and_hold_nav(u, hold, ENTRY)
    m = performance_metrics(nav)
    active = [a for a, x in zip(hold.columns, u) if x > 1e-8]
    est = ctx["entry"].set_index("asset_id")
    add(ctx["checks"], f"{model}:entry_tradeable",
        bool((est.loc[active, "tradestatus"].astype(int) == 1).all()
             and (est.loc[active, "volume"].astype(float) > 0).all()),
        f"n={len(active)}")
    return nav, m


def main(out: Path, return_basis: str) -> int:
    task02 = TASK02 if return_basis == "simple" else HERE / "results_log"
    inputs = load_inputs(task02)
    checks = []
    check_inputs(inputs, checks)
    est, hold, bench = inputs["est"], inputs["hold"], inputs["bench"]
    entry_status = inputs["entry"]
    ids = list(est.columns)
    mu = est.mean()

    navs, rows, comp_rows, daily_rows = {}, [], [], []
    check_ctx = {"entry": entry_status, "checks": checks}

    for model in MODEL_ORDER:
        sub = inputs["weights"][inputs["weights"].model_id == model]
        status = str(sub["status"].iloc[0]) if len(sub) else "missing"
        diag = next((d for d in inputs["diagnostics"] if d["model_id"] == model), {})
        if status != "optimal":
            # 上游失败模型保留原状态与空业绩，不重写成 optimal。
            rows.append(dict(model_id=model, role=ROLES[model], source="task02",
                             status=status, policy="buy_hold", n_assets="",
                             note=f"upstream status={status}; 不评价"))
            comp_rows.append(dict(model_id=model, role=ROLES[model], source="task02",
                                  status=status, solver="task02",
                                  seconds=diag.get("seconds"),
                                  note=f"upstream status={status}; 不评价"))
            continue
        w = sub.set_index("asset_id")["invested_weight"].reindex(ids)
        try:
            u = validate_weights(w, ids)
        except ValueError as exc:
            rows.append(dict(model_id=model, role=ROLES[model], source="task02",
                             status="fail", policy="buy_hold", n_assets="",
                             note=str(exc)))
            comp_rows.append(dict(model_id=model, role=ROLES[model], source="task02",
                                  status="fail", note=str(exc)))
            continue
        nav, m = evaluate_model(model, u, hold, check_ctx)
        navs[model] = nav
        rows.append(dict(model_id=model, role=ROLES[model], source="task02",
                         status=status, return_basis=return_basis, policy="buy_hold",
                         n_assets=int((u > 1e-8).sum()), **m,
                         max_weight=float(u.max()), solver="task02",
                         seconds=diag.get("seconds"), lambda_value=diag.get("lambda_value"),
                         note=""))
        comp_rows.append(dict(model_id=model, role=ROLES[model], source="task02",
                              status=status, return_basis=return_basis,
                              n_assets=int((u > 1e-8).sum()),
                              **m, max_weight=float(u.max()),
                              solver="task02", seconds=diag.get("seconds"),
                              lambda_value=diag.get("lambda_value"), note=""))
        for date, r in nav.pct_change().dropna().items():
            daily_rows.append({"date": date, "model_id": model, "gross_return": float(r)})

    # ---- 基准：等权、MV、CVaR、VaR 启发式（只读估计期） ----
    R = est.to_numpy()
    # 等权由任务2 交付（299 只 1/N），这里只复算核对，不重复列出。
    if "equal" in navs:
        equal_u = np.full(len(ids), 1.0 / len(ids))
        equal_nav = buy_and_hold_nav(equal_u, hold, ENTRY)
        diff = float(np.max(np.abs(equal_nav.to_numpy() - navs["equal"].to_numpy())))
        add(checks, "equal:reproduced_from_task02", diff < 1e-12, f"max diff={diff:.3e}")
    plans = [("mv", mean_variance(R, PROTOCOL["benchmarks"]["mv"]["sigma_max_daily"],
                                  ids, mu=mu.to_numpy()))]
    cvar_w, cvar_info = cvar_portfolio(R, 0.95, 0.017, ids, mu=mu.to_numpy())
    plans.append(("cvar_a95", (cvar_w, cvar_info)))
    # CVaR 无解时不把空权重交给 VaR：warm start 仅在成功时提供。
    cvar_ok = cvar_w is not None and cvar_info.get("status") == "optimal"
    var_warm = {"cvar_a95": cvar_w} if cvar_ok else {}

    bench_weights = {}
    for model_id, (w, info) in plans:
        if w is None:
            rows.append(dict(model_id=model_id, role=ROLES[model_id], source="task03",
                             status=info.get("status", "fail"), policy="buy_hold",
                             n_assets="", note=info.get("reason", "")))
            comp_rows.append(dict(model_id=model_id, role=ROLES[model_id],
                                  source="task03", status=info.get("status", "fail"),
                                  solver=info.get("solver"), seconds=info.get("seconds"),
                                  note=info.get("reason", "")))
            continue
        u = validate_weights(w, ids)
        bench_weights[model_id] = (u, info.get("status"))
        nav, m = evaluate_model(model_id, u, hold, check_ctx)
        navs[model_id] = nav
        note = ""
        if model_id == "cvar_a95":
            note = f"zeta={info.get('zeta', float('nan')):.6g}; 经验CVaR={info.get('empirical_cvar', float('nan')):.6g}"
            add(checks, "cvar:binding", abs(info["empirical_cvar"] - 0.017) < 1e-5,
                info["empirical_cvar"])
        if model_id == "mv":
            add(checks, "mv:risk_binding", abs(info["risk_daily"] - 0.02) < 1e-6,
                info["risk_daily"])
        rows.append(dict(model_id=model_id, role=ROLES[model_id], source="task03",
                         status=info.get("status"), return_basis="simple", policy="buy_hold",
                         n_assets=int((u > 1e-8).sum()), **m,
                         max_weight=float(u.max()), solver=info.get("solver"),
                         seconds=info.get("seconds"), alpha=info.get("alpha", np.nan),
                         loss_max=0.017 if model_id in ("cvar_a95",) else np.nan,
                         note=note))
        comp_rows.append(dict(model_id=model_id, role=ROLES[model_id], source="task03",
                              status=info.get("status"), return_basis="simple",
                              n_assets=int((u > 1e-8).sum()),
                              **m, max_weight=float(u.max()), solver=info.get("solver"),
                              seconds=info.get("seconds"), objective=info.get("objective"),
                              note=note))
        for date, r in nav.pct_change().dropna().items():
            daily_rows.append({"date": date, "model_id": model_id, "gross_return": float(r)})

    for seed in PROTOCOL["benchmarks"]["var_heuristic"]["seeds"]:
        model_id = f"var_a95_s{seed}"
        w, info = var_heuristic(R, 0.95, 0.017, ids, 3000, seed,
                                mu=mu.to_numpy(), warm_starts=var_warm)
        if w is None:
            rows.append(dict(model_id=model_id, role=ROLES.get(model_id, "sensitivity"),
                             source="task03", status=info.get("status"), policy="buy_hold",
                             n_assets="", note=info.get("reason", "")))
            comp_rows.append(dict(model_id=model_id, role=ROLES.get(model_id, "sensitivity"),
                                  source="task03", status=info.get("status"),
                                  solver=info.get("solver"), seconds=info.get("seconds"),
                                  alpha=0.95, loss_max=0.017, budget=3000, seed=seed,
                                  note=info.get("reason", "")))
            continue
        u = validate_weights(w, ids)
        bench_weights[model_id] = (u, info.get("status"))
        nav, m = evaluate_model(model_id, u, hold, check_ctx)
        navs[model_id] = nav
        note = (f"选中 {info.get('selected_candidate_id')}；可行 {info.get('feasible_count')}；"
                f"经验VaR={info.get('empirical_var', float('nan')):.6g}")
        add(checks, f"{model_id}:var_within_limit",
            info["empirical_var"] <= 0.017 + 1e-10, info["empirical_var"])
        rows.append(dict(model_id=model_id, role=ROLES.get(model_id, "sensitivity"),
                         source="task03", status=info.get("status"),
                         return_basis="simple", policy="buy_hold",
                         n_assets=int((u > 1e-8).sum()), **m,
                         max_weight=float(u.max()), solver=info.get("solver"),
                         seconds=info.get("seconds"), alpha=0.95, loss_max=0.017,
                         budget=3000, seed=seed, note=note))
        comp_rows.append(dict(model_id=model_id, role=ROLES.get(model_id, "sensitivity"),
                              source="task03", status=info.get("status"),
                              return_basis="simple",
                              n_assets=int((u > 1e-8).sum()), **m,
                              max_weight=float(u.max()), solver=info.get("solver"),
                              seconds=info.get("seconds"), objective=info.get("objective"),
                              alpha=0.95, loss_max=0.017, budget=3000, seed=seed,
                              note=note))
        for date, r in nav.pct_change().dropna().items():
            daily_rows.append({"date": date, "model_id": model_id, "gross_return": float(r)})

    # ---- 沪深300价格指数参照 ----
    idx = bench.loc[hold.index, "000300.SH"].astype(float)
    if idx.isna().any():
        raise SystemExit("指数参照存在缺失")
    nav = pd.Series(np.concatenate([[1.0], np.cumprod(1 + idx.to_numpy())]),
                    index=[ENTRY, *idx.index], name="nav")
    navs["csi300_index"] = nav
    m = performance_metrics(nav)
    rows.append(dict(model_id="csi300_index", role="reference", source="reference",
                     status="reference", return_basis="simple", policy="reference", n_assets="",
                     **m, max_weight="", note="沪深300价格指数，仅作参照"))
    comp_rows.append(dict(model_id="csi300_index", role="reference",
                          source="reference", status="reference", return_basis="simple", **m,
                          note="沪深300价格指数，仅作参照"))
    for date, r in nav.pct_change().dropna().items():
        daily_rows.append({"date": date, "model_id": "csi300_index",
                           "gross_return": float(r)})

    # ---- 与任务2 交付对照（独立复算） ----
    verification = []
    t2m = inputs["t2_metrics"].set_index(["model_id", "policy"])
    t2nav = inputs["t2_nav"]
    for model in MODEL_ORDER:
        if model not in navs:
            continue
        got = next(r for r in rows if r["model_id"] == model)
        ref = t2m.loc[(model, "buy_hold")]
        diffs = {k: abs(float(got[k]) - float(ref[k])) for k in
                 ("cumulative_return", "annualized_return", "annualized_vol",
                  "sharpe", "max_drawdown", "final_nav")}
        worst = max(diffs.values())
        verification.append({"check": f"task02:{model}:metrics_reproduced",
                             "passed": worst < 1e-10, "detail": f"max diff={worst:.3e}"})
        col = f"{model}_buy_hold"
        nav_err = float(np.max(np.abs(navs[model].to_numpy() - t2nav[col].to_numpy())))
        verification.append({"check": f"task02:{model}:nav_reproduced",
                             "passed": nav_err < 1e-10, "detail": f"max diff={nav_err:.3e}"})
        add(checks, f"{model}:n_days_21", int(got["n_days"]) == 21, got["n_days"])

    # ---- 写盘 ----
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics_fields = ["model_id", "role", "source", "status", "return_basis",
                      "policy", "n_assets",
                      "n_days", "cumulative_return", "annualized_return",
                      "annualized_vol", "sharpe", "max_drawdown", "final_nav",
                      "max_weight", "daily_mean", "daily_sd", "solver", "seconds",
                      "lambda_value", "alpha", "loss_max", "budget", "seed",
                      "objective", "note"]
    metrics.reindex(columns=[f for f in metrics_fields if f in metrics.columns]).to_csv(
        out / "metrics.csv", index=False, encoding="utf-8")
    comparison = pd.DataFrame(comp_rows)
    comparison.reindex(columns=[f for f in metrics_fields if f in comparison.columns]).to_csv(
        out / "comparison.csv", index=False, encoding="utf-8")
    nav_frame = pd.DataFrame({k: v for k, v in navs.items()})
    nav_frame.index.name = "date"
    nav_frame.to_csv(out / "nav.csv", encoding="utf-8")
    pd.DataFrame(daily_rows).to_csv(out / "daily_returns.csv", index=False, encoding="utf-8")

    weight_rows = []
    names = {}
    for model_id, (u, status) in bench_weights.items():
        for a, x in zip(ids, u):
            weight_rows.append(dict(model_id=model_id, asset_id=a,
                                    invested_weight=float(x), status=status))
    pd.DataFrame(weight_rows).to_csv(out / "weights_benchmarks.csv", index=False,
                                     encoding="utf-8")

    lines = [f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']}"
             + (f" :: {c['detail']}" if c["detail"] else "") for c in checks]
    (out / "checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    vlines = [f"[{'PASS' if v['passed'] else 'FAIL'}] {v['check']} :: {v['detail']}"
              for v in verification]
    (out / "verification.txt").write_text("\n".join(vlines) + "\n", encoding="utf-8")

    manifest = {
        "task": "task03-csi300",
        "task02_return_basis": return_basis,
        "benchmark_estimation_return_basis": "simple",
        "task02_weights_sha256": sha256(task02 / "weights.csv"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_version": PROTOCOL["data_version"],
        "entry_date": ENTRY,
        "test_start": "2025-04-01",
        "test_end": "2025-04-30",
        "n_test_return_days": int(len(hold)),
        "protocol": PROTOCOL,
        "inputs": {f: sha256(DATA / f) for f in
                   ("estimation_returns.csv", "holding_returns.csv",
                    "benchmark_returns.csv", "entry_status.csv")},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__},
        "checks_passed": int(sum(c["passed"] for c in checks)),
        "checks_total": len(checks),
        "verification_passed": int(sum(v["passed"] for v in verification)),
        "verification_total": len(verification),
    }
    (out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "protocol.json").write_text(
        json.dumps(PROTOCOL, indent=2, ensure_ascii=False), encoding="utf-8")

    show = metrics[["model_id", "status", "n_assets", "cumulative_return",
                    "annualized_vol", "max_drawdown"]]
    print(show.to_string(index=False))
    write_figures(navs, out)
    print(f"\nchecks {sum(c['passed'] for c in checks)}/{len(checks)}; "
          f"verification {sum(v['passed'] for v in verification)}/{len(verification)}")
    return 0 if all(c["passed"] for c in checks) and all(v["passed"] for v in verification) else 1


def write_figures(navs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = [m for m in ["paper_style", "l1_cv", "equal", "mv", "cvar_a95",
                        "var_a95_s0", "csi300_index"] if m in navs]
    if not main:
        return
    labels = {"paper_style": "Paper-style L1 (main)",
              "l1_cv": "L1 CV (implementation comparison)", "equal": "Equal weight",
              "mv": "Mean-variance (sigma<=2%)",
              "cvar_a95": "CVaR 95% (L<=1.7%)",
              "var_a95_s0": "VaR heuristic 95%",
              "csi300_index": "CSI 300 price index"}
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for m in main:
        ax.plot([pd.Timestamp(x) for x in navs[m].index], navs[m].to_numpy(),
                label=labels.get(m, m), linewidth=1.5)
    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_title("CSI 300 experiment: entry 2025-03-31 close, 21 trading days")
    ax.set_ylabel("NAV (entry close = 1)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "figures" / "nav_main.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    for m in main:
        v = navs[m].to_numpy()
        dd = v / np.maximum.accumulate(v) - 1
        ax.plot([pd.Timestamp(x) for x in navs[m].index], dd,
                label=labels.get(m, m), linewidth=1.5)
    ax.set_title("Drawdown from running peak (peak includes entry NAV=1)")
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "figures" / "drawdown_main.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--return-basis", choices=("simple", "log"), default="simple")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or (OUT if args.return_basis == "simple" else HERE / "results_task03_log")
    sys.exit(main(out, args.return_basis))
