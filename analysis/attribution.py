"""策略归因分析模块 (Performance Attribution)

借鉴 Brinson-Fachler 归因模型，将 ETF 组合的超额收益分解为：
- **资产配置效应**：因超配/低配某类 ETF 带来的收益
- **个券选择效应**：因在同类中选择了更优标的带来的收益
- **交互效应**：配置与选择的交叉影响

同时提供收益分解、时间归因和因子暴露归因。

主要接口
--------
- :func:`brinson_attribution`          Brinson 归因
- :func:`return_decomposition`         收益分解
- :func:`time_attribution`             时间归因
- :func:`factor_exposure_attribution`  因子暴露归因
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =========================================================================
# 1. Brinson 归因
# =========================================================================
def brinson_attribution(
    portfolio_returns: Dict[str, float],
    benchmark_returns: Dict[str, float],
    portfolio_weights: Dict[str, float],
    benchmark_weights: Dict[str, float],
    sector_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Brinson-Fachler 归因分析

    将组合相对基准的超额收益分解为配置效应、选择效应和交互效应。

    Parameters
    ----------
    portfolio_returns : dict
        {ETF代码: 期间收益率}，组合内各 ETF 的实际收益。
    benchmark_returns : dict
        {ETF代码: 期间收益率}，基准中各 ETF 的收益。
    portfolio_weights : dict
        {ETF代码: 权重}，组合的配置权重（和为 1）。
    benchmark_weights : dict
        {ETF代码: 权重}，基准的配置权重（和为 1）。
    sector_map : dict, optional
        {ETF代码: 板块名}。如提供，按板块聚合归因结果。

    Returns
    -------
    dict
        - total_allocation: 总配置效应
        - total_selection: 总选择效应
        - total_interaction: 总交互效应
        - total_active_return: 总超额收益
        - detail: 每只 ETF 的归因明细
        - sector_summary: 按板块聚合的结果（如提供 sector_map）
    """
    # 取交集
    all_codes = sorted(set(portfolio_returns) & set(benchmark_returns)
                       & set(portfolio_weights) & set(benchmark_weights))
    if not all_codes:
        return _empty_brinson()

    details = []
    total_alloc = 0.0
    total_select = 0.0
    total_interact = 0.0

    for code in all_codes:
        wp = portfolio_weights.get(code, 0.0)
        wb = benchmark_weights.get(code, 0.0)
        rp = portfolio_returns.get(code, 0.0)
        rb = benchmark_returns.get(code, 0.0)

        # Brinson-Fachler 分解
        # 配置效应: (wp - wb) * rb
        alloc = (wp - wb) * rb
        # 选择效应: wb * (rp - rb)
        select = wb * (rp - rb)
        # 交互效应: (wp - wb) * (rp - rb)
        interact = (wp - wb) * (rp - rb)

        total_alloc += alloc
        total_select += select
        total_interact += interact

        details.append({
            "code": code,
            "weight_portfolio": round(wp, 6),
            "weight_benchmark": round(wb, 6),
            "return_portfolio": round(rp, 6),
            "return_benchmark": round(rb, 6),
            "allocation_effect": round(alloc, 6),
            "selection_effect": round(select, 6),
            "interaction_effect": round(interact, 6),
            "total_effect": round(alloc + select + interact, 6),
        })

    total_active = total_alloc + total_select + total_interact

    result = {
        "total_allocation": round(total_alloc, 6),
        "total_selection": round(total_select, 6),
        "total_interaction": round(total_interact, 6),
        "total_active_return": round(total_active, 6),
        "detail": details,
    }

    # 按板块聚合
    if sector_map:
        sector_agg: Dict[str, Dict[str, float]] = {}
        for d in details:
            sector = sector_map.get(d["code"], "其他")
            if sector not in sector_agg:
                sector_agg[sector] = {"allocation": 0, "selection": 0, "interaction": 0}
            sector_agg[sector]["allocation"] += d["allocation_effect"]
            sector_agg[sector]["selection"] += d["selection_effect"]
            sector_agg[sector]["interaction"] += d["interaction_effect"]
        result["sector_summary"] = {
            s: {k: round(v, 6) for k, v in vals.items()}
            for s, vals in sector_agg.items()
        }

    return result


def _empty_brinson() -> Dict[str, Any]:
    return {
        "total_allocation": 0.0, "total_selection": 0.0,
        "total_interaction": 0.0, "total_active_return": 0.0,
        "detail": [],
    }


# =========================================================================
# 2. 收益分解
# =========================================================================
def return_decomposition(
    net_curve: List[float],
    trade_signals: Optional[List[Dict[str, Any]]] = None,
    transaction_cost: float = 3e-4,
) -> Dict[str, Any]:
    """将策略收益分解为多个来源

    Parameters
    ----------
    net_curve : list[float]
        逐日净值曲线。
    trade_signals : list[dict], optional
        交易信号列表（含 action, price, date）。
    transaction_cost : float
        单边手续费率。

    Returns
    -------
    dict
        - total_return: 总收益
        - trading_return: 交易贡献的收益（持仓期涨跌）
        - cost_drag: 交易成本拖累
        - holding_period_return: 持仓期收益
        - n_trades: 总交易次数
        - avg_holding_days: 平均持仓天数
    """
    if len(net_curve) < 2:
        return {"total_return": 0.0, "trading_return": 0.0, "cost_drag": 0.0,
                "holding_period_return": 0.0, "n_trades": 0, "avg_holding_days": 0}

    curve = np.asarray(net_curve, dtype=float)
    initial = curve[0]
    final = curve[-1]
    total_return = final / initial - 1.0

    # 逐日收益分解
    daily_rets = np.diff(curve) / curve[:-1]
    trading_days = len(daily_rets)

    # 统计交易次数和成本
    n_trades = 0
    total_cost_drag = 0.0
    holding_days = 0

    if trade_signals:
        # 统计买入/卖出次数
        buys = [s for s in trade_signals if s.get("action") == 1]
        sells = [s for s in trade_signals if s.get("action") == 2]
        n_trades = len(buys) + len(sells)

        # 估算交易成本（每次交易按成交额 × 手续费率）
        for s in trade_signals:
            if s.get("action") in (1, 2):
                price = s.get("price", 0)
                # 粗略估算成交额占比（用净值代替）
                total_cost_drag += transaction_cost

        # 估算平均持仓天数
        if buys:
            holding_days = trading_days // max(len(buys), 1)
    else:
        # 无交易信号时，假设全程持有
        holding_days = trading_days

    holding_return = total_return + total_cost_drag  # 还原成本前的收益

    return {
        "total_return": round(total_return, 6),
        "trading_return": round(holding_return, 6),
        "cost_drag": round(-total_cost_drag, 6),
        "holding_period_return": round(holding_return, 6),
        "n_trades": n_trades,
        "avg_holding_days": holding_days,
        "trading_days": trading_days,
    }


# =========================================================================
# 3. 时间归因
# =========================================================================
def time_attribution(
    net_curve: List[float],
    dates: Optional[List] = None,
    freq: str = "M",
) -> Dict[str, Any]:
    """按时间段拆解收益来源

    Parameters
    ----------
    net_curve : list[float]
        逐日净值曲线。
    dates : list, optional
        日期序列（与 net_curve 等长）。None 时用整数索引。
    freq : str
        分段频率：``"M"`` 月度、``"W"`` 周度、``"Q"`` 季度。

    Returns
    -------
    dict
        - periods: [{period, return, cumulative_return, ...}]
        - best_period: 最佳时段
        - worst_period: 最差时段
        - win_rate: 正收益时段占比
    """
    if len(net_curve) < 2:
        return {"periods": [], "best_period": None, "worst_period": None, "win_rate": 0.0}

    curve = np.asarray(net_curve, dtype=float)

    if dates is not None and len(dates) == len(curve):
        idx = pd.DatetimeIndex(dates)
    else:
        idx = pd.RangeIndex(len(curve))

    # 构建净值 Series
    nav = pd.Series(curve, index=idx)

    # 按频率重采样
    if isinstance(idx, pd.DatetimeIndex):
        freq_map = {"W": "W", "M": "ME", "Q": "QE"}
        resample_freq = freq_map.get(freq, "ME")
        # 取每个时段的最后一个净值
        period_nav = nav.resample(resample_freq).last().dropna()
    else:
        # 非日期索引：按固定窗口切分
        window = {"W": 5, "M": 21, "Q": 63}.get(freq, 21)
        period_nav = nav.iloc[::window]
        if nav.index[-1] not in period_nav.index:
            period_nav = pd.concat([period_nav, nav.iloc[[-1]]])

    # 计算各期收益
    periods = []
    prev = None
    for i, (dt, val) in enumerate(period_nav.items()):
        if prev is not None and prev > 0:
            period_ret = val / prev - 1.0
            cum_ret = val / curve[0] - 1.0
            period_label = str(dt)[:10] if hasattr(dt, "strftime") else f"period_{i}"
            periods.append({
                "period": period_label,
                "return": round(period_ret, 6),
                "cumulative_return": round(cum_ret, 6),
                "start_value": round(prev, 2),
                "end_value": round(val, 2),
            })
        prev = val

    if not periods:
        return {"periods": [], "best_period": None, "worst_period": None, "win_rate": 0.0}

    rets = [p["return"] for p in periods]
    best_idx = int(np.argmax(rets))
    worst_idx = int(np.argmin(rets))
    wins = sum(1 for r in rets if r > 0)

    return {
        "periods": periods,
        "best_period": periods[best_idx]["period"],
        "best_return": rets[best_idx],
        "worst_period": periods[worst_idx]["period"],
        "worst_return": rets[worst_idx],
        "win_rate": round(wins / len(rets), 4) if rets else 0.0,
        "n_periods": len(periods),
    }


# =========================================================================
# 4. 因子暴露归因
# =========================================================================
def factor_exposure_attribution(
    dfs: Dict[str, pd.DataFrame],
    portfolio_weights_history: List[Dict[str, float]],
    factor_weights: Dict[str, float],
    col: str = "close",
) -> Dict[str, Any]:
    """因子暴露归因：将组合收益分解为对各因子的暴露

    Parameters
    ----------
    dfs : dict
        {ETF代码: DataFrame}。
    portfolio_weights_history : list[dict]
        每期权重列表，每项 ``{ETF代码: 权重}``。
    factor_weights : dict
        {因子名: 权重}，表示各因子在组合得分中的重要性。
    col : str
        价格列名。

    Returns
    -------
    dict
        - factor_contributions: {因子名: 贡献收益}
        - residual: 残差收益（不能由因子解释的部分）
        - factor_exposures: 各期因子暴露度
    """
    codes = list(dfs.keys())
    if not codes or not portfolio_weights_history:
        return {"factor_contributions": {}, "residual": 0.0, "factor_exposures": []}

    # 计算各 ETF 的日收益率
    returns_dict = {}
    for code in codes:
        df = dfs.get(code)
        if df is None or df.empty or col not in df.columns:
            continue
        prices = df[col].astype(float)
        returns_dict[code] = prices.pct_change().dropna()

    if not returns_dict:
        return {"factor_contributions": {}, "residual": 0.0, "factor_exposures": []}

    returns_df = pd.DataFrame(returns_dict).dropna()
    if returns_df.empty:
        return {"factor_contributions": {}, "residual": 0.0, "factor_exposures": []}

    n_periods = min(len(portfolio_weights_history), len(returns_df))
    if n_periods == 0:
        return {"factor_contributions": {}, "residual": 0.0, "factor_exposures": []}

    # 简化版因子暴露计算：
    # 对每个因子，计算 ETF 池中该因子信号的加权平均值作为组合暴露
    # 然后用暴露 × 因子收益近似 = 因子贡献
    # 这里用动量、波动率、成交量作为代理因子

    factor_contributions = {}
    exposures_history = []

    # 动量因子：过去 20 日收益率
    mom_dict = {}
    for code in codes:
        if code in returns_df.columns and len(returns_df) >= 20:
            mom_dict[code] = returns_df[code].rolling(20).sum().iloc[-1] if len(returns_df) >= 20 else 0

    # 波动率因子：过去 20 日波动率
    vol_dict = {}
    for code in codes:
        if code in returns_df.columns and len(returns_df) >= 20:
            vol_dict[code] = returns_df[code].rolling(20).std().iloc[-1] if len(returns_df) >= 20 else 0

    # 计算组合的因子暴露时序
    for t in range(n_periods):
        w = portfolio_weights_history[t] if t < len(portfolio_weights_history) else {}
        # 动量暴露
        mom_exp = sum(w.get(c, 0) * mom_dict.get(c, 0) for c in codes if c in mom_dict)
        # 波动率暴露
        vol_exp = sum(w.get(c, 0) * vol_dict.get(c, 0) for c in codes if c in vol_dict)

        exposures_history.append({
            "period": t,
            "momentum_exposure": round(mom_exp, 6),
            "volatility_exposure": round(vol_exp, 6),
        })

    # 简化归因：用平均暴露 × 因子实际收益
    if exposures_history:
        avg_mom_exp = np.mean([e["momentum_exposure"] for e in exposures_history])
        avg_vol_exp = np.mean([e["volatility_exposure"] for e in exposures_history])

        # 因子收益近似
        mom_factor_ret = np.mean([mom_dict.get(c, 0) for c in codes if c in mom_dict]) if mom_dict else 0
        vol_factor_ret = np.mean([vol_dict.get(c, 0) for c in codes if c in vol_dict]) if vol_dict else 0

        factor_contributions["momentum"] = round(float(avg_mom_exp * mom_factor_ret), 6)
        factor_contributions["volatility"] = round(float(avg_vol_exp * vol_factor_ret), 6)

    # 计算总因子贡献和残差
    total_factor = sum(factor_contributions.values())

    # 组合实际收益
    port_rets = []
    for t in range(min(n_periods, len(returns_df))):
        w = portfolio_weights_history[t] if t < len(portfolio_weights_history) else {}
        period_ret = sum(w.get(c, 0) * returns_df.iloc[t].get(c, 0) for c in codes)
        port_rets.append(period_ret)
    actual_total = sum(port_rets) if port_rets else 0

    residual = actual_total - total_factor

    return {
        "factor_contributions": factor_contributions,
        "total_factor_contribution": round(total_factor, 6),
        "actual_return": round(actual_total, 6),
        "residual": round(residual, 6),
        "factor_exposures": exposures_history,
    }


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("attribution_test")

    # 1. Brinson 归因
    port_rets = {"A": 0.05, "B": 0.03, "C": -0.02, "D": 0.08}
    bench_rets = {"A": 0.04, "B": 0.05, "C": -0.01, "D": 0.02}
    port_w = {"A": 0.3, "B": 0.2, "C": 0.1, "D": 0.4}
    bench_w = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    sector_map = {"A": "科技", "B": "科技", "C": "消费", "D": "消费"}

    brinson = brinson_attribution(port_rets, bench_rets, port_w, bench_w, sector_map)
    log.info(f"\nBrinson 归因:")
    log.info(f"  配置效应: {brinson['total_allocation']:+.4%}")
    log.info(f"  选择效应: {brinson['total_selection']:+.4%}")
    log.info(f"  交互效应: {brinson['total_interaction']:+.4%}")
    log.info(f"  总超额:   {brinson['total_active_return']:+.4%}")
    log.info(f"  板块汇总: {brinson.get('sector_summary', {})}")

    # 2. 收益分解
    np.random.seed(42)
    nav = [100000]
    for _ in range(252):
        nav.append(nav[-1] * (1 + np.random.normal(0.0003, 0.01)))
    signals = [{"action": 1, "price": nav[i], "date": f"2024-{i // 21 + 1:02d}-01"}
               for i in range(0, 252, 30)]

    decomp = return_decomposition(nav, signals)
    log.info(f"\n收益分解: 总收益={decomp['total_return']:+.2%} "
             f"交易收益={decomp['trading_return']:+.2%} "
             f"成本拖累={decomp['cost_drag']:+.4%}")

    # 3. 时间归因
    dates = pd.date_range("2024-01-01", periods=len(nav))
    ta = time_attribution(nav, dates.tolist(), freq="M")
    log.info(f"\n时间归因: {ta['n_periods']} 个时段, "
             f"最佳={ta['best_period']}({ta.get('best_return', 0):+.2%}), "
             f"最差={ta['worst_period']}({ta.get('worst_return', 0):+.2%}), "
             f"胜率={ta['win_rate']:.1%}")

    # 4. 因子暴露归因
    np.random.seed(42)
    n = 300
    dfs = {}
    for code in ["A", "B", "C"]:
        close = np.cumprod(1 + np.random.randn(n) * 0.01 + 0.001) * 10
        dfs[code] = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n),
                                   "close": close})

    weights_hist = [{"A": 0.4, "B": 0.3, "C": 0.3}] * 10
    fea = factor_exposure_attribution(dfs, weights_hist, {"momentum": 0.5, "volatility": 0.5})
    log.info(f"\n因子暴露归因: 因子贡献={fea['total_factor_contribution']:+.4%} "
             f"残差={fea['residual']:+.4%}")

    log.info("\n=== attribution.py 冒烟测试通过 ===")
