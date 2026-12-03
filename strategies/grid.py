"""网格交易策略（Grid Trading）

ETF 最经典的震荡市策略：在价格区间内布设一组等距网格，
价格每跌一格买一份、每涨一格卖一份，赚取波段差价。

设计要点
--------
1. **自动生成网格**：基于支撑/阻力位或用户给定价格区间，自动生成等距网格。
2. **独立回测**：不依赖 RL env 的 0/1/2 动作接口，自己模拟资金账户，
   精确控制每格买卖份数。
3. **可解释**：输出网格表、每笔交易记录、净值曲线、收益统计。
4. **对比基准**：与买入持有对比，直观看到震荡市的超额收益。

核心概念
--------
- **网格区间**：[lower, upper]，价格在此区间内运行才有效
- **网格数**：把区间等分成 N 格，每格宽度 = (upper - lower) / N
- **每格资金**：总资金 / N，每格对应一份买单
- **触发逻辑**：价格从某格下穿上格 → 买一份；从某格上穿下格 → 卖一份

主要接口
--------
- :func:`generate_grid`       生成网格点位表
- :func:`run_grid_backtest`   网格策略回测
- :func:`grid_summary`        汇总统计
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 网格生成
# =========================================================================
def generate_grid(
    lower: float,
    upper: float,
    n_grids: int = 10,
    current_price: Optional[float] = None,
) -> Dict[str, Any]:
    """生成等距网格点位表

    Parameters
    ----------
    lower : float
        网格下界（支撑位）。
    upper : float
        网格上界（阻力位）。
    n_grids : int, default 10
        网格数量（把 [lower, upper] 等分成 n_grids 格）。
    current_price : float, optional
        当前价，用于标记当前位于第几格。

    Returns
    -------
    dict
        - ``levels``: list[float]，网格点位（含 lower 和 upper，共 n_grids+1 个点）
        - ``lower`` / ``upper``: 边界
        - ``n_grids``: 网格数
        - ``step``: 每格宽度
        - ``current_price``: 当前价
        - ``current_grid``: 当前价所在格序号（0 = 最低格）
        - ``grid_pct``: 每格涨跌幅（相对 lower）
    """
    if lower <= 0 or upper <= 0 or lower >= upper:
        return {"levels": [], "lower": lower, "upper": upper, "n_grids": 0,
                "step": 0.0, "current_price": current_price, "current_grid": -1,
                "grid_pct": 0.0}
    if n_grids < 2:
        n_grids = 2

    step = (upper - lower) / n_grids
    levels = [lower + i * step for i in range(n_grids + 1)]

    # 当前价所在格
    current_grid = -1
    if current_price is not None and current_price > 0:
        for i in range(n_grids):
            if levels[i] <= current_price < levels[i + 1]:
                current_grid = i
                break
        if current_price >= upper:
            current_grid = n_grids - 1
        elif current_price <= lower:
            current_grid = 0

    grid_pct = step / lower  # 每格相对下界的涨跌幅

    return {
        "levels": levels,
        "lower": lower,
        "upper": upper,
        "n_grids": n_grids,
        "step": step,
        "current_price": current_price,
        "current_grid": current_grid,
        "grid_pct": grid_pct,
    }


def generate_grid_from_sr(
    sr: Dict[str, Any],
    n_grids: int = 10,
    padding: float = 0.02,
) -> Dict[str, Any]:
    """基于支撑/阻力位自动生成网格

    Parameters
    ----------
    sr : dict
        ``find_support_resistance`` 的输出。
    n_grids : int
        网格数。
    padding : float, default 0.02
        在支撑/阻力位外侧留 2% 的缓冲（避免价格刚好在边界）。

    Returns
    -------
    dict
        :func:`generate_grid` 的输出。
    """
    supports = sr.get("support", [])
    resistances = sr.get("resistance", [])
    current = float(sr.get("current_price", 0.0))

    # 取最近的支撑和阻力
    lower = float(supports[-1]) if supports else (current * 0.9 if current > 0 else 1.0)
    upper = float(resistances[0]) if resistances else (current * 1.1 if current > 0 else 2.0)

    # 加缓冲
    lower = lower * (1 - padding)
    upper = upper * (1 + padding)

    # 确保 lower < current < upper
    if current > 0:
        if lower >= current:
            lower = current * 0.9
        if upper <= current:
            upper = current * 1.1

    return generate_grid(lower, upper, n_grids, current_price=current)


# =========================================================================
# 2. 网格策略回测
# =========================================================================
def run_grid_backtest(
    df: pd.DataFrame,
    grid: Dict[str, Any],
    total_capital: float = 100_000.0,
    transaction_cost: float = 3e-4,
    col: str = "close",
) -> Dict[str, Any]:
    """在历史数据上回测网格策略

    策略逻辑
    --------
    - 每格分配资金 = total_capital / n_grids
    - 价格从第 i 格跌入第 i-1 格 → 买一份（用该格资金）
    - 价格从第 i 格涨入第 i+1 格 → 卖一份（卖出该格持仓）
    - 每次买卖按格资金 / 当前价 计算份数

    Parameters
    ----------
    df : DataFrame
        历史 K 线，需含 date 和 col 列。
    grid : dict
        :func:`generate_grid` 的输出。
    total_capital : float
        总资金。
    transaction_cost : float
        单边手续费率。
    col : str
        价格列。

    Returns
    -------
    dict
        - ``net_curve``: list[float]，逐日净值
        - ``dates``: list[str]，对应日期
        - ``trades``: list[dict]，每笔交易记录
        - ``final_net_worth`` / ``total_return`` / ``annualized_return``
        - ``max_drawdown`` / ``sharpe`` / ``volatility``
        - ``n_buys`` / ``n_sells`` / ``total_cost``
        - ``grid``: 传入的 grid 配置
        - ``per_grid_stats``: 每格的盈亏统计
    """
    if df is None or df.empty or col not in df.columns:
        return _empty_backtest_result(grid)
    levels = grid.get("levels", [])
    n_grids = grid.get("n_grids", 0)
    if n_grids < 2 or len(levels) < 3:
        return _empty_backtest_result(grid)

    prices = df[col].astype(float).values
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").values

    # 每格资金
    capital_per_grid = total_capital / n_grids

    # 账户状态
    cash = total_capital
    shares = 0.0
    # 每格持仓记录：grid_holdings[i] = 该格买入的份数（用于卖出时按 FIFO）
    # 简化：每格独立管理一份资金，买入时记录该格的持仓和成本
    grid_shares = [0.0] * n_grids       # 每格当前持仓份数
    grid_cost = [0.0] * n_grids         # 每格累计买入成本

    # 净值曲线
    net_curve: List[float] = [total_capital]
    date_list: List[str] = [str(dates[0]) if len(dates) > 0 else ""]
    trades: List[Dict[str, Any]] = []

    # 上一日所在格
    def _get_grid_idx(price: float) -> int:
        for i in range(n_grids):
            if levels[i] <= price < levels[i + 1]:
                return i
        if price >= levels[-1]:
            return n_grids - 1
        return 0

    prev_idx = _get_grid_idx(float(prices[0]))

    # 初始化：在起始价所在格以下的格预先买入（建底仓）
    # 这样价格向上时能卖出获利
    init_idx = prev_idx
    for i in range(init_idx):
        # 第 i 格（i < init_idx）在起始价下方，预先买入
        buy_price = (levels[i] + levels[i + 1]) / 2  # 网格中点
        shares_to_buy = capital_per_grid / buy_price
        cost = shares_to_buy * buy_price * transaction_cost
        if cash >= shares_to_buy * buy_price + cost:
            cash -= (shares_to_buy * buy_price + cost)
            grid_shares[i] += shares_to_buy
            grid_cost[i] += shares_to_buy * buy_price
            shares += shares_to_buy

    net_curve[0] = cash + shares * float(prices[0])

    # 逐日回测
    for t in range(1, len(prices)):
        price = float(prices[t])
        cur_idx = _get_grid_idx(price)

        # 价格跨格：逐格处理（避免跳格漏单）
        if cur_idx > prev_idx:
            # 价格上涨，逐格卖出
            for i in range(prev_idx, cur_idx):
                if grid_shares[i] > 0:
                    # 卖出第 i 格的持仓
                    sell_shares = grid_shares[i]
                    proceeds = sell_shares * price
                    cost = proceeds * transaction_cost
                    cash += (proceeds - cost)
                    buy_cost = grid_cost[i]
                    pnl = proceeds - cost - buy_cost
                    trades.append({
                        "date": str(dates[t]),
                        "price": price,
                        "action": "卖出",
                        "grid": i,
                        "shares": sell_shares,
                        "amount": proceeds,
                        "cost": cost,
                        "pnl": pnl,
                        "pnl_pct": pnl / buy_cost if buy_cost > 0 else 0.0,
                    })
                    grid_shares[i] = 0.0
                    grid_cost[i] = 0.0
                    shares -= sell_shares
        elif cur_idx < prev_idx:
            # 价格下跌，逐格买入
            for i in range(prev_idx, cur_idx, -1):
                # 在第 i-1 格买入（i-1 是新进入的格）
                target = i - 1
                if grid_shares[target] == 0:  # 该格空仓才买
                    buy_price = price
                    invest = capital_per_grid
                    if cash >= invest:
                        shares_to_buy = invest / buy_price
                        cost = shares_to_buy * buy_price * transaction_cost
                        cash -= (shares_to_buy * buy_price + cost)
                        grid_shares[target] += shares_to_buy
                        grid_cost[target] += shares_to_buy * buy_price
                        shares += shares_to_buy
                        trades.append({
                            "date": str(dates[t]),
                            "price": price,
                            "action": "买入",
                            "grid": target,
                            "shares": shares_to_buy,
                            "amount": shares_to_buy * buy_price,
                            "cost": cost,
                            "pnl": 0.0,
                            "pnl_pct": 0.0,
                        })

        prev_idx = cur_idx
        net_worth = cash + shares * price
        net_curve.append(net_worth)
        date_list.append(str(dates[t]))

    # 期末清仓统计
    final_price = float(prices[-1])
    final_net = cash + shares * final_price
    total_return = final_net / total_capital - 1.0

    # 年化收益
    trading_days = max(len(net_curve) - 1, 1)
    annualized = (1.0 + total_return) ** (252.0 / trading_days) - 1.0

    # 波动率
    curve_arr = np.array(net_curve, dtype=float)
    log_rets = np.diff(np.log(np.maximum(curve_arr, 1e-8)))
    vol = float(np.std(log_rets, ddof=1) * np.sqrt(252)) if len(log_rets) > 1 else 0.0

    # 夏普比率
    if len(log_rets) > 1 and np.std(log_rets) > 0:
        sharpe = float(np.mean(log_rets) / np.std(log_rets, ddof=1) * np.sqrt(252))
    else:
        sharpe = 0.0

    # 最大回撤
    cummax = np.maximum.accumulate(curve_arr)
    drawdown = (curve_arr - cummax) / cummax
    max_dd = float(drawdown.min())

    # 交易统计
    n_buys = sum(1 for tr in trades if tr["action"] == "买入")
    n_sells = sum(1 for tr in trades if tr["action"] == "卖出")
    total_cost = sum(tr["cost"] for tr in trades)
    sell_trades = [tr for tr in trades if tr["action"] == "卖出"]
    wins = sum(1 for tr in sell_trades if tr["pnl"] > 0)
    win_rate = wins / len(sell_trades) if sell_trades else 0.0
    total_pnl = sum(tr["pnl"] for tr in sell_trades)

    # 每格统计
    per_grid: Dict[int, Dict[str, float]] = {}
    for i in range(n_grids):
        grid_trades = [tr for tr in sell_trades if tr["grid"] == i]
        grid_pnl = sum(tr["pnl"] for tr in grid_trades)
        grid_buys = sum(1 for tr in trades if tr["action"] == "买入" and tr["grid"] == i)
        grid_sells = len(grid_trades)
        per_grid[i] = {
            "lower": levels[i],
            "upper": levels[i + 1],
            "n_buys": grid_buys,
            "n_sells": grid_sells,
            "pnl": grid_pnl,
            "pnl_pct": grid_pnl / capital_per_grid if capital_per_grid > 0 else 0.0,
        }

    return {
        "net_curve": net_curve,
        "dates": date_list,
        "trades": trades,
        "final_net_worth": final_net,
        "total_return": total_return,
        "annualized_return": annualized,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "volatility": vol,
        "n_buys": n_buys,
        "n_sells": n_sells,
        "total_cost": total_cost,
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "grid": grid,
        "per_grid_stats": per_grid,
        "capital_per_grid": capital_per_grid,
    }


def _empty_backtest_result(grid: Dict[str, Any]) -> Dict[str, Any]:
    """空回测结果"""
    return {
        "net_curve": [],
        "dates": [],
        "trades": [],
        "final_net_worth": 0.0,
        "total_return": 0.0,
        "annualized_return": 0.0,
        "max_drawdown": 0.0,
        "sharpe": 0.0,
        "volatility": 0.0,
        "n_buys": 0,
        "n_sells": 0,
        "total_cost": 0.0,
        "win_rate": 0.0,
        "total_pnl": 0.0,
        "grid": grid,
        "per_grid_stats": {},
        "capital_per_grid": 0.0,
    }


# =========================================================================
# 3. 汇总统计与对比基准
# =========================================================================
def grid_summary(grid_result: Dict[str, Any],
                 bh_return: Optional[float] = None) -> Dict[str, Any]:
    """网格策略汇总

    Parameters
    ----------
    grid_result : dict
        :func:`run_grid_backtest` 的输出。
    bh_return : float, optional
        买入持有的同期收益率，用于对比。

    Returns
    -------
    dict
        - ``headline``: 一句话摘要
        - ``excess_return``: 超额收益（相对买入持有）
        - ``best_grid`` / ``worst_grid``: 盈利最多/最少的格
        - ``avg_trades_per_grid``: 平均每格交易次数
    """
    total_ret = grid_result.get("total_return", 0.0)
    n_buys = grid_result.get("n_buys", 0)
    n_sells = grid_result.get("n_sells", 0)
    win_rate = grid_result.get("win_rate", 0.0)
    total_pnl = grid_result.get("total_pnl", 0.0)
    per_grid = grid_result.get("per_grid_stats", {})

    # 超额收益
    excess = total_ret - bh_return if bh_return is not None else None

    # 最优/最差网格
    best_grid = None
    worst_grid = None
    if per_grid:
        grid_items = list(per_grid.items())
        grid_items.sort(key=lambda x: x[1]["pnl"], reverse=True)
        best_grid = {"grid": int(grid_items[0][0]), **grid_items[0][1]}
        worst_grid = {"grid": int(grid_items[-1][0]), **grid_items[-1][1]}

    avg_trades = (n_buys + n_sells) / len(per_grid) if per_grid else 0.0

    # 一句话摘要
    if total_ret > 0:
        headline = f"网格策略累计收益 {total_ret:+.2%}，胜率 {win_rate:.1%}，共 {n_buys + n_sells} 笔交易"
    else:
        headline = f"网格策略亏损 {total_ret:+.2%}，胜率 {win_rate:.1%}，共 {n_buys + n_sells} 笔交易"

    if excess is not None:
        if excess > 0:
            headline += f"，超额收益 +{excess:.2%}（跑赢买入持有）"
        else:
            headline += f"，超额收益 {excess:+.2%}（跑输买入持有）"

    return {
        "headline": headline,
        "excess_return": excess,
        "best_grid": best_grid,
        "worst_grid": worst_grid,
        "avg_trades_per_grid": avg_trades,
        "total_pnl": total_pnl,
        "win_rate": win_rate,
        "n_trades": n_buys + n_sells,
    }


def buy_hold_return(df: pd.DataFrame, col: str = "close") -> float:
    """计算买入持有收益率（作为对比基准）"""
    if df is None or df.empty or col not in df.columns:
        return 0.0
    s = df[col].astype(float)
    if len(s) < 2 or s.iloc[0] <= 0:
        return 0.0
    return float(s.iloc[-1] / s.iloc[0] - 1.0)


# =========================================================================
# 4. 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("grid_test")

    np.random.seed(42)
    n = 300
    dates = pd.date_range("2024-01-01", periods=n)

    # 构造震荡市数据：价格在 4.0~5.0 之间来回波动
    base = 4.5
    noise = np.random.randn(n) * 0.05
    # 加入周期性震荡
    cycle = np.sin(np.linspace(0, 8 * np.pi, n)) * 0.3
    close = base + cycle + noise
    close = np.maximum(close, 3.5)  # 不低于 3.5

    df = pd.DataFrame({
        "date": dates,
        "open": close * 0.99,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
        "volume": np.random.randint(100000, 500000, n),
        "amount": close * 200000,
    })

    log.info("=== 网格交易策略 冒烟测试 ===")

    # 生成网格
    grid = generate_grid(lower=3.8, upper=5.2, n_grids=7, current_price=float(close[-1]))
    log.info(f"网格区间: {grid['lower']:.2f} ~ {grid['upper']:.2f}")
    log.info(f"网格数: {grid['n_grids']}, 每格宽度: {grid['step']:.4f} ({grid['grid_pct']:.2%})")
    log.info(f"网格点位: {[f'{l:.3f}' for l in grid['levels']]}")
    log.info(f"当前价 {close[-1]:.3f} 在第 {grid['current_grid']} 格")

    # 回测
    result = run_grid_backtest(df, grid, total_capital=100_000.0)
    bh_ret = buy_hold_return(df)

    summary = grid_summary(result, bh_return=bh_ret)
    log.info(f"回测结果: {summary['headline']}")
    log.info(f"买入持有收益: {bh_ret:+.2%}")
    log.info(f"夏普比率: {result['sharpe']:.3f}")
    log.info(f"最大回撤: {result['max_drawdown']:.2%}")
    log.info(f"总交易笔数: {result['n_buys']} 买 + {result['n_sells']} 卖 = {summary['n_trades']}")
    log.info(f"总手续费: {result['total_cost']:.2f}")
    log.info(f"已实现盈亏: {result['total_pnl']:.2f}")

    # 每格统计
    log.info("每格盈亏:")
    for g, stats in result["per_grid_stats"].items():
        log.info(f"  第{g}格 [{stats['lower']:.3f}~{stats['upper']:.3f}]: "
                 f"{stats['n_buys']}买/{stats['n_sells']}卖, PnL={stats['pnl']:+.2f} ({stats['pnl_pct']:+.2%})")

    assert result["n_buys"] > 0, "应至少有一次买入"
    assert result["n_sells"] > 0, "应至少有一次卖出"
    assert result["total_return"] != 0, "收益率不应为 0"
    log.info("✅ 冒烟测试通过")
