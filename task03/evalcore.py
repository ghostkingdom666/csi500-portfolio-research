"""任务3 公共评价核心：权重校验、一次建仓持有的净值、统一指标、经验 VaR/CVaR。

口径（见 task03/contract.md，冻结后不得单方修改）：
- 只接受 invested_weight（非负、和为 1），拒绝未归一化的 raw_coefficient；
- 建仓日收盘 V0=1，不产生收益；首笔收益为建仓后首个交易日收盘到收盘；
- 一次建仓后持有，权重随价格漂移：V_t = Σ_i u_i ∏_{s<=t}(1+r_s,i)；
- 收益为小数日简单收益，0.02 表示 2%；
- 年化 D=252，样本标准差 ddof=1，无风险利率 rf=0（研究假设）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


EVALUABLE_STATUSES = frozenset({"optimal", "feasible_heuristic"})


class WeightError(ValueError):
    """权重不满足评价契约。"""


def validate_weights(weights, assets, tol: float = 1e-8) -> np.ndarray:
    """校验并返回按 assets 顺序排列的 numpy 权重向量。

    拒绝：重复标签、缺资产、多资产、NaN、负值、和不为 1。
    """
    s = pd.Series(weights, dtype=float)
    if not s.index.is_unique:
        dup = sorted(set(s.index[s.index.duplicated()]))
        raise WeightError(f"权重存在重复资产标签：{dup}")
    asset_set = set(assets)
    missing = [a for a in assets if a not in s.index]
    extra = [a for a in s.index if a not in asset_set]
    if missing or extra:
        raise WeightError(f"资产不匹配：缺少 {missing}，多出 {extra}")
    s = s.reindex(list(assets))
    values = s.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise WeightError("权重含 NaN 或无穷值")
    if (values < -tol).any():
        raise WeightError(f"权重存在负值：{values.min():.6g}")
    total = values.sum()
    if abs(total - 1.0) > tol:
        raise WeightError(f"权重和不为 1：{total:.12f}")
    return values


def reject_raw_coefficients(raw) -> None:
    """评价入口显式拒收原始系数，避免未归一化向量进入净值。"""
    if raw is not None:
        raise WeightError("评价只接受 invested_weight，不接受 raw_coefficient")


def buy_and_hold_nav(u, returns: pd.DataFrame, entry_date,
                     v0: float = 1.0) -> pd.Series:
    """一次建仓后持有：返回 index=[entry_date, 首个收益日, ...] 的净值序列。"""
    if returns.empty:
        raise ValueError("收益窗口为空")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("收益矩阵含 NaN 或无穷值")
    w = np.asarray(u, dtype=float)
    if w.shape != (returns.shape[1],):
        raise ValueError(f"权重维度 {w.shape} 与收益列数 {returns.shape[1]} 不一致")
    growth = np.cumprod(1.0 + returns.to_numpy(dtype=float), axis=0)
    values = (growth * w[None, :]).sum(axis=1) * v0
    index = pd.Index([entry_date, *returns.index])
    return pd.Series(np.concatenate([[v0], values]), index=index, name="nav")


def rebalanced_nav(u, returns: pd.DataFrame, entry_date,
                   v0: float = 1.0) -> pd.Series:
    """每日恢复固定权重的对照口径，仅用于测试与诊断，不作为主结果。"""
    w = np.asarray(u, dtype=float)
    port = returns.to_numpy(dtype=float) @ w
    values = np.cumprod(1.0 + port) * v0
    index = pd.Index([entry_date, *returns.index])
    return pd.Series(np.concatenate([[v0], values]), index=index, name="nav_rebalanced")


def portfolio_log_returns(u, asset_log_returns: pd.DataFrame,
                          policy: str = "buy_hold") -> pd.Series:
    """由资产对数收益构造组合对数收益，不直接对资产对数收益加权。

    daily_rebalanced 使用 g_p,t = log(sum_i u_i * exp(g_i,t))。
    buy_hold 先累积各资产增长因子，再计算每日组合净值的对数差分；
    这等价于用当日开始时漂移后的持仓权重代入同一聚合公式。
    """
    g = asset_log_returns.to_numpy(dtype=float)
    w = np.asarray(u, dtype=float)
    if g.ndim != 2 or g.size == 0 or not np.isfinite(g).all():
        raise ValueError("资产对数收益必须是非空且有限的 T×N 矩阵")
    if w.shape != (g.shape[1],) or not np.isfinite(w).all():
        raise ValueError("权重维度不匹配或含非有限值")
    if (w < 0).any() or not np.isclose(w.sum(), 1.0, atol=1e-8, rtol=0.0):
        raise ValueError("权重必须非负且和为 1")
    if policy not in {"buy_hold", "daily_rebalanced"}:
        raise ValueError("policy 必须是 buy_hold 或 daily_rebalanced")
    log_w = np.full(w.shape, -np.inf, dtype=float)
    positive = w > 0
    log_w[positive] = np.log(w[positive])

    if policy == "daily_rebalanced":
        # logsumexp 避免直接 exp(g) 在极端值下溢出/溢出。
        from scipy.special import logsumexp
        values = logsumexp(log_w[None, :] + g, axis=1)
    else:
        from scipy.special import logsumexp
        log_nav = logsumexp(log_w[None, :] + np.cumsum(g, axis=0), axis=1)
        values = np.diff(np.concatenate([[0.0], log_nav]))
    return pd.Series(values, index=asset_log_returns.index, name=f"portfolio_log_return_{policy}")


def performance_metrics(nav: pd.Series, rf: float = 0.0, D: int = 252) -> dict:
    """由净值序列计算统一指标；nav[0]=V0。零波动或样本不足时 Sharpe 返回 None。"""
    v = np.asarray(nav, dtype=float)
    if v.size < 2:
        raise ValueError("净值序列至少需要 V0 和一个收益日")
    if not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("净值序列非正或含非有限值")
    n = v.size - 1
    daily = v[1:] / v[:-1] - 1.0
    total = v[-1] / v[0] - 1.0
    annual = (v[-1] / v[0]) ** (D / n) - 1.0
    sd = float(daily.std(ddof=1)) if n > 1 else float("nan")
    vol = float(np.sqrt(D) * sd) if np.isfinite(sd) else None
    mean = float(daily.mean())
    sharpe = float(np.sqrt(D) * (mean - rf / D) / sd) if (np.isfinite(sd) and sd > 0) else None
    peak = np.maximum.accumulate(v)
    mdd = float((v / peak - 1.0).min())
    return {
        "cumulative_return": float(total),
        "annualized_return": float(annual),
        "annualized_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "n_days": int(n),
        "final_nav": float(v[-1]),
        "daily_mean": mean,
        "daily_sd": sd if np.isfinite(sd) else None,
    }


def empirical_var_cvar(losses, alpha: float) -> tuple[float, float]:
    """经验 VaR / CVaR。

    VaR 取损失升序第 ceil(alpha*T) 个；CVaR 用最小化定义
    CVaR = min_zeta zeta + 1/(T(1-alpha)) * sum_t (L_t - zeta)^+。
    """
    x = np.sort(np.asarray(losses, dtype=float))
    if x.size == 0:
        raise ValueError("损失序列为空")
    if not (0 < alpha < 1):
        raise ValueError("alpha 必须在 (0,1)")
    if not np.isfinite(x).all():
        raise ValueError("损失序列含非有限值")
    k = int(np.ceil(alpha * x.size))
    var = float(x[k - 1])
    tail = float(np.maximum(0.0, x - var).sum())
    cvar = var + tail / (x.size * (1.0 - alpha))
    return var, cvar


def estimation_risk_statistics(returns: pd.DataFrame, alphas=(.95, .99)) -> list[dict]:
    """Equal-weight estimation risks, with distinct daily VaR and CVaR fields."""
    if returns.empty or returns.shape[1] == 0:
        raise ValueError("estimation returns must be nonempty")
    losses = -returns.to_numpy(dtype=float).mean(axis=1)
    rows = []
    for alpha in alphas:
        var, cvar = empirical_var_cvar(losses, alpha)
        rows.append({"portfolio_id": "equal", "alpha": float(alpha),
                     "empirical_var": var, "empirical_cvar": cvar,
                     "daily_sd": float(losses.std(ddof=1)),
                     "n_days": len(returns), "n_assets": returns.shape[1],
                     "estimation_start": str(returns.index[0]),
                     "estimation_end": str(returns.index[-1]), "unit": "decimal_daily_loss"})
    return rows
