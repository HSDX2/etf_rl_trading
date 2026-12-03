"""策略回测与评估模块

基于 :class:`agents.env.ETFTradingEnv` 的 env-backtester：将任意策略
（``obs -> action`` 可调用对象）在历史数据上跑完整 episode，统一计算
净值曲线、夏普、最大回撤、胜率等指标，并支持多策略横向对比。

设计要点
--------
1. **统一接口**：策略即 ``Callable[[np.ndarray], int]``，返回 0/1/2，
   无论是规则策略还是训练好的 RL 模型（经 :func:`agents.model.rl_policy` 适配）都可直接接入。
2. **复用环境**：回测即跑一个 episode，与训练用同一环境，避免训练/回测偏差。
3. **基准策略**：内置买入持有、MA5/MA20 金叉死叉、RSI 超买超卖，便于评估 RL 增量价值。
4. **可扩展**：新增策略只需实现 ``policy_fn(obs) -> int``。

不依赖 Backtrader（如需可另写适配器）；该实现等价于 FinRL 风格的 env-backtester。
"""
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agents.env import ETFTradingEnv

logger = logging.getLogger(__name__)

# 策略函数类型：观测向量 -> 动作（0=持有, 1=买入, 2=卖出）
PolicyFn = Callable[[np.ndarray], int]


# =========================================================================
# 核心：单策略回测
# =========================================================================
def run_backtest(df: pd.DataFrame,
                 policy_fn: PolicyFn,
                 initial_balance: float = 1e5,
                 window: int = 5,
                 transaction_cost: float = 3e-4,
                 reward_type: str = "differential_sharpe",
                 seed: Optional[int] = None) -> Dict[str, Any]:
    """在历史数据 ``df`` 上用 ``policy_fn`` 跑一次完整回测

    Parameters
    ----------
    df : DataFrame
        历史 K 线，需包含 :data:`agents.env.REQUIRED_COLUMNS`。
    policy_fn : callable
        ``obs -> action``，动作取值 0/1/2。
    initial_balance : float
        初始资金。
    window : int
        观测窗口长度（需与策略期望一致）。
    transaction_cost : float
        单边手续费率。
    reward_type : str
        奖励函数类型（回测指标计算与奖励类型无关，仅影响 env 内部）。

    Returns
    -------
    dict
        关键字段：
        - ``net_curve`` : list[float]，逐 step 净值曲线（含初始点）
        - ``actions`` : list[int]，逐 step 动作（用于信号标记）
        - ``trade_signals`` : list[dict]，每次动作的日期/价格/动作
        - ``final_net_worth / total_return / annualized_return / sharpe
           / max_drawdown / volatility / n_trades / win_rate``
    """
    env = ETFTradingEnv(
        df, initial_balance=initial_balance, window=window,
        transaction_cost=transaction_cost, reward_type=reward_type,
    )
    obs, info = env.reset(seed=seed)

    net_curve: List[float] = [env.net_worth]
    actions: List[int] = []
    trade_signals: List[Dict[str, Any]] = []
    # 记录每笔"卖出平仓"的盈亏，用于胜率
    realized_pnl: List[float] = []
    prev_position_value: float = 0.0  # 持仓市值

    terminated = truncated = False
    while not (terminated or truncated):
        action = int(policy_fn(obs))
        # 记录信号（基于当前 step 对应的日期与价格）
        cur_row = env.df.iloc[env.current_step]
        trade_signals.append({
            "date": pd.Timestamp(cur_row["date"]).strftime("%Y-%m-%d"),
            "price": float(cur_row["close"]),
            "action": action,
        })

        # 平仓前持仓市值
        prev_pos_val = env.shares_held * float(cur_row["close"])

        obs, reward, terminated, truncated, info = env.step(action)
        net_curve.append(env.net_worth)
        actions.append(action)

        # 若该步发生卖出（仓位下降），记录实现盈亏（粗略：基于净值变化扣除现金影响）
        new_pos_val = env.shares_held * float(env.df.iloc[env.current_step]["close"])
        if new_pos_val < prev_pos_val - 1e-6:
            # 估算该笔卖出的实现盈亏 = 持仓减少部分对应的近似盈利
            realized_pnl.append(env.net_worth - (net_curve[-2] if len(net_curve) >= 2 else env.net_worth))

    metrics = _compute_metrics(net_curve, env, realized_pnl)
    metrics["net_curve"] = net_curve
    metrics["actions"] = actions
    metrics["trade_signals"] = trade_signals
    metrics["n_steps"] = len(actions)
    return metrics


def _compute_metrics(net_curve: List[float], env: ETFTradingEnv,
                     realized_pnl: List[float]) -> Dict[str, Any]:
    """汇总回测指标"""
    curve = np.asarray(net_curve, dtype=float)
    initial = env.initial_balance
    n = len(curve)
    total_return = curve[-1] / initial - 1.0

    # 年化收益
    trading_days = max(n - 1, 1)
    annualized = (1.0 + total_return) ** (252.0 / trading_days) - 1.0

    # 波动率（对数收益的年化标准差）
    log_rets = np.diff(np.log(np.maximum(curve, 1e-8)))
    vol = float(np.std(log_rets, ddof=1) * np.sqrt(252)) if len(log_rets) > 1 else 0.0

    # 胜率
    if realized_pnl:
        wins = sum(1 for p in realized_pnl if p > 0)
        win_rate = wins / len(realized_pnl)
    else:
        win_rate = 0.0

    return {
        "final_net_worth": float(curve[-1]),
        "total_return": float(total_return),
        "annualized_return": float(annualized),
        "sharpe": float(env._sharpe()),
        "max_drawdown": float(env._max_drawdown()),
        "volatility": vol,
        "n_trades": int(realized_pnl.__len__()),  # 平仓次数
        "win_rate": float(win_rate),
        "n_buys": int(env.n_buys),
        "n_sells": int(env.n_sells),
        "total_cost": float(env.total_cost),
    }


# =========================================================================
# 基准策略
# =========================================================================
def buy_hold_policy(obs: np.ndarray) -> int:
    """买入持有策略：首步买入，之后持有

    实现为始终返回"买入"，env 在现金耗尽后自动忽略后续买入，等效于满仓持有。
    """
    return 1


def ma_cross_policy(obs: np.ndarray) -> int:
    """MA5/MA20 金叉死叉策略

    观测向量布局（9 维）：
    ``[daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]``
    """
    ma5_dev = float(obs[2])
    ma20_dev = float(obs[3])
    position = float(obs[7])
    # 金叉：价格站上 MA5 且 MA5 站上 MA20（两偏离均 > 0），空仓或低仓时买入
    if ma5_dev > 0 and ma20_dev > 0 and position < 0.3:
        return 1
    # 死叉：跌破 MA5 或 MA20，持仓时卖出
    if (ma5_dev < 0 or ma20_dev < 0) and position > 0.1:
        return 2
    return 0


def rsi_policy(obs: np.ndarray, oversold: float = 30.0,
               overbought: float = 70.0) -> int:
    """RSI 超买超卖策略：超卖买入、超买卖出

    ``rsi_norm`` 在 obs[4]，已归一化到 [0,1]，乘 100 还原。
    """
    rsi = float(obs[4]) * 100.0
    position = float(obs[7])
    if rsi < oversold and position < 0.3:
        return 1
    if rsi > overbought and position > 0.1:
        return 2
    return 0


def make_rsi_policy(oversold: float = 30.0, overbought: float = 70.0) -> PolicyFn:
    """返回带参数的 RSI 策略"""
    def _policy(obs: np.ndarray) -> int:
        return rsi_policy(obs, oversold=oversold, overbought=overbought)
    return _policy


# =========================================================================
# 多策略对比
# =========================================================================
def compare_strategies(df: pd.DataFrame,
                       policies: Dict[str, PolicyFn],
                       initial_balance: float = 1e5,
                       window: int = 5,
                       transaction_cost: float = 3e-4,
                       seed: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """对比多个策略的回测表现

    Parameters
    ----------
    df : DataFrame
        历史数据。
    policies : dict
        策略名 -> policy_fn。

    Returns
    -------
    summary : DataFrame
        各策略关键指标对比表（按夏普降序）。
    details : dict
        每个策略的完整 metrics（含净值曲线、信号）。
    """
    details: Dict[str, Dict] = {}
    rows: List[Dict[str, Any]] = []
    for name, fn in policies.items():
        logger.info(f"回测策略: {name}")
        m = run_backtest(df, fn, initial_balance=initial_balance, window=window,
                         transaction_cost=transaction_cost, seed=seed)
        details[name] = m
        rows.append({
            "strategy": name,
            "total_return": f"{m['total_return']:+.2%}",
            "annualized": f"{m['annualized_return']:+.2%}",
            "sharpe": f"{m['sharpe']:.3f}",
            "max_drawdown": f"{m['max_drawdown']:+.2%}",
            "volatility": f"{m['volatility']:.2%}",
            "win_rate": f"{m['win_rate']:.1%}",
            "n_trades": m["n_trades"],
            "final_net_worth": f"{m['final_net_worth']:.0f}",
        })
    summary = pd.DataFrame(rows)
    # 按夏普数值降序（先转 float）
    if not summary.empty:
        summary["_sort"] = summary["sharpe"].astype(float)
        summary = summary.sort_values("_sort", ascending=False).drop(columns=["_sort"])
        summary = summary.reset_index(drop=True)
    return summary, details


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("backtest_test")

    from agents.env import make_synthetic_df

    df = make_synthetic_df(n=300, seed=42)
    log.info(f"合成数据: {len(df)} 行")

    policies = {
        "买入持有": buy_hold_policy,
        "MA金叉死叉": ma_cross_policy,
        "RSI超买超卖": make_rsi_policy(30, 70),
    }
    summary, details = compare_strategies(df, policies)
    log.info("策略对比:\n" + summary.to_string(index=False))

    # 打印每策略前 5 个信号
    for name, m in details.items():
        sigs = m["trade_signals"][:5]
        log.info(f"[{name}] 前5信号: {sigs}")
    log.info("=== backtest.py 冒烟测试通过 ===")
