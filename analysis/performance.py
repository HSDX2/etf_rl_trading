"""交易日历绩效回顾模块

参考 KairoTrend 的 Performance Analytics，把回测的净值曲线转化为：
1. **逐日 P&L 日历**：类似 GitHub 贡献热力图，红绿色块直观展示每日盈亏
2. **月度统计表**：各月收益、胜率、最大回撤、交易次数
3. **滚动指标**：30 日滚动夏普、滚动最大回撤

数据来源
--------
- 回测输出的 ``net_curve``（逐 step 净值）+ ``trade_signals``（日期/价格/动作）
- 与 dashboard 中已有的 ``details`` dict 对接

返回结构
--------
- ``build_pnl_calendar(net_curve, dates)``  : 逐日 P&L DataFrame
- ``monthly_stats(pnl_df)``                 : 月度统计
- ``rolling_metrics(pnl_df)``               : 滚动指标
- ``performance_summary(detail, df)``        : 综合摘要
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 逐日 P&L 构建
# =========================================================================
def build_pnl_calendar(
    net_curve: List[float],
    dates: List[str],
    initial_balance: float = 100_000.0,
) -> pd.DataFrame:
    """把回测净值曲线转化为逐日 P&L DataFrame

    Parameters
    ----------
    net_curve : list[float]
        逐 step 净值（含初始点），长度 = n_steps + 1。
    dates : list[str]
        与 net_curve 对应的日期列表（长度需 >= len(net_curve)）。
    initial_balance : float
        初始资金（用于计算收益率）。

    Returns
    -------
    pd.DataFrame
        列：date, net_worth, daily_pnl, daily_return, cum_return
    """
    if not net_curve or len(net_curve) < 2:
        return pd.DataFrame(columns=["date", "net_worth", "daily_pnl", "daily_return", "cum_return"])

    # 对齐日期和净值
    n = len(net_curve)
    if len(dates) >= n:
        dates = dates[:n]
    else:
        # 日期不够时用序号填充
        dates = list(dates) + [f"day_{i}" for i in range(len(dates), n)]

    df = pd.DataFrame({
        "date": pd.to_datetime(dates, errors="coerce"),
        "net_worth": net_curve,
    })

    # 逐日盈亏
    df["daily_pnl"] = df["net_worth"].diff().fillna(df["net_worth"].iloc[0] - initial_balance)
    df["daily_return"] = df["net_worth"].pct_change().fillna(
        (df["net_worth"].iloc[0] - initial_balance) / initial_balance
    )
    df["cum_return"] = df["net_worth"] / initial_balance - 1.0

    # 过滤无效日期
    df = df[df["date"].notna()].reset_index(drop=True)
    return df


# =========================================================================
# 2. 月度统计
# =========================================================================
def monthly_stats(pnl_df: pd.DataFrame) -> pd.DataFrame:
    """按月汇总收益、胜率、波动率、最大回撤

    Parameters
    ----------
    pnl_df : pd.DataFrame
        build_pnl_calendar 的输出。

    Returns
    -------
    pd.DataFrame
        列：year_month, month, total_return, n_days, win_rate, avg_daily_pnl,
        volatility, max_drawdown, n_positive, n_negative
    """
    if pnl_df is None or pnl_df.empty:
        return pd.DataFrame()

    df = pnl_df.copy()
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df["month_label"] = df["date"].dt.strftime("%Y-%m")

    grouped = df.groupby("year_month")

    stats_list = []
    for ym, group in grouped:
        rets = group["daily_return"].values
        pnl = group["daily_pnl"].values
        net = group["net_worth"].values

        # 月度总收益
        total_ret = (net[-1] / net[0] - 1.0) if net[0] > 0 else 0.0

        # 胜率（盈利天数 / 总天数）
        n_pos = int(np.sum(pnl > 0))
        n_neg = int(np.sum(pnl < 0))
        n_total = len(pnl)
        win_rate = n_pos / n_total if n_total > 0 else 0.0

        # 波动率（日收益标准差 × sqrt(252)）
        vol = float(np.std(rets, ddof=1) * np.sqrt(252)) if len(rets) > 1 else 0.0

        # 月内最大回撤
        peak = np.maximum.accumulate(net)
        dd = (net - peak) / peak
        max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0

        # 月度夏普（粗略）
        sharpe = float(np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(252)) if len(rets) > 1 and np.std(rets, ddof=1) > 0 else 0.0

        stats_list.append({
            "year_month": ym,
            "month_label": group["date"].iloc[0].strftime("%Y-%m"),
            "total_return": round(total_ret, 4),
            "n_days": n_total,
            "win_rate": round(win_rate, 4),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "avg_daily_pnl": round(float(np.mean(pnl)), 2),
            "volatility": round(vol, 4),
            "max_drawdown": round(max_dd, 4),
            "sharpe": round(sharpe, 2),
        })

    result = pd.DataFrame(stats_list)
    if not result.empty:
        result = result.sort_values("year_month").reset_index(drop=True)
    return result


# =========================================================================
# 3. 滚动指标
# =========================================================================
def rolling_metrics(pnl_df: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """计算滚动夏普、滚动最大回撤等

    Parameters
    ----------
    pnl_df : pd.DataFrame
        build_pnl_calendar 的输出。
    window : int
        滚动窗口大小（默认 30 天）。

    Returns
    -------
    pd.DataFrame
        列：date, rolling_sharpe, rolling_max_dd, rolling_volatility, rolling_return
    """
    if pnl_df is None or pnl_df.empty or len(pnl_df) < window:
        return pd.DataFrame()

    df = pnl_df.copy()
    rets = df["daily_return"]

    # 滚动夏普：均值/标准差 × sqrt(252)
    rolling_mean = rets.rolling(window=window, min_periods=window // 2).mean()
    rolling_std = rets.rolling(window=window, min_periods=window // 2).std(ddof=1)
    rolling_sharpe = (rolling_mean / rolling_std * np.sqrt(252)).fillna(0.0)

    # 滚动波动率
    rolling_vol = (rolling_std * np.sqrt(252)).fillna(0.0)

    # 滚动收益
    rolling_ret = rets.rolling(window=window, min_periods=window // 2).apply(
        lambda x: (1 + x).prod() - 1, raw=True
    ).fillna(0.0)

    # 滚动最大回撤
    net = df["net_worth"]
    rolling_dd = []
    for i in range(len(net)):
        start = max(0, i - window + 1)
        sub = net.iloc[start:i + 1].values
        if len(sub) < 2:
            rolling_dd.append(0.0)
            continue
        peak = np.maximum.accumulate(sub)
        dd = (sub - peak) / peak
        rolling_dd.append(float(np.min(dd)))
    rolling_dd = pd.Series(rolling_dd, index=df.index)

    return pd.DataFrame({
        "date": df["date"],
        "rolling_sharpe": rolling_sharpe.round(2),
        "rolling_max_dd": rolling_dd.round(4),
        "rolling_volatility": rolling_vol.round(4),
        "rolling_return": rolling_ret.round(4),
    })


# =========================================================================
# 4. 综合摘要
# =========================================================================
def performance_summary(
    detail: Dict[str, Any],
    df: pd.DataFrame,
    initial_balance: float = 100_000.0,
) -> Dict[str, Any]:
    """生成绩效回顾综合摘要

    Parameters
    ----------
    detail : dict
        单策略回测结果（run_backtest 返回的 dict）。
    df : DataFrame
        原始 K 线数据（用于获取日期）。
    initial_balance : float
        初始资金。

    Returns
    -------
    dict
        - pnl_df: 逐日 P&L DataFrame
        - monthly: 月度统计 DataFrame
        - rolling: 滚动指标 DataFrame
        - best_day, worst_day: 最佳/最差交易日
        - best_month, worst_month: 最佳/最差月
        - streak: 连续盈利/亏损天数
        - summary_text: 文字摘要
    """
    net_curve = detail.get("net_curve", [])
    if not net_curve or len(net_curve) < 2:
        return _empty_summary()

    # 获取日期
    dates = []
    if df is not None and not df.empty and "date" in df.columns:
        dates = [str(d) for d in df["date"].values]
    # net_curve 比 df 多一个初始点
    dates = [dates[0] if dates else "2000-01-01"] + dates

    # 逐日 P&L
    pnl_df = build_pnl_calendar(net_curve, dates, initial_balance)
    if pnl_df.empty:
        return _empty_summary()

    # 月度统计
    monthly = monthly_stats(pnl_df)

    # 滚动指标
    rolling = rolling_metrics(pnl_df, window=30)

    # 最佳/最差交易日
    best_idx = pnl_df["daily_pnl"].idxmax()
    worst_idx = pnl_df["daily_pnl"].idxmin()
    best_day = {
        "date": pnl_df.loc[best_idx, "date"].strftime("%Y-%m-%d"),
        "pnl": round(float(pnl_df.loc[best_idx, "daily_pnl"]), 2),
        "return": round(float(pnl_df.loc[best_idx, "daily_return"]), 4),
    }
    worst_day = {
        "date": pnl_df.loc[worst_idx, "date"].strftime("%Y-%m-%d"),
        "pnl": round(float(pnl_df.loc[worst_idx, "daily_pnl"]), 2),
        "return": round(float(pnl_df.loc[worst_idx, "daily_return"]), 4),
    }

    # 最佳/最差月
    best_month = worst_month = None
    if not monthly.empty:
        bm_idx = monthly["total_return"].idxmax()
        wm_idx = monthly["total_return"].idxmin()
        best_month = {
            "month": monthly.loc[bm_idx, "month_label"],
            "return": round(float(monthly.loc[bm_idx, "total_return"]), 4),
        }
        worst_month = {
            "month": monthly.loc[wm_idx, "month_label"],
            "return": round(float(monthly.loc[wm_idx, "total_return"]), 4),
        }

    # 连续盈利/亏损天数
    pnl_sign = np.sign(pnl_df["daily_pnl"].values)
    max_win_streak = max_loss_streak = 0
    current_streak = 0
    prev_sign = 0
    for s in pnl_sign:
        if s == prev_sign and s != 0:
            current_streak += 1
        else:
            current_streak = 1 if s != 0 else 0
        if s > 0:
            max_win_streak = max(max_win_streak, current_streak)
        elif s < 0:
            max_loss_streak = max(max_loss_streak, current_streak)
        prev_sign = s

    # 文字摘要
    total_ret = float(pnl_df["cum_return"].iloc[-1])
    n_days = len(pnl_df)
    n_pos = int(np.sum(pnl_df["daily_pnl"] > 0))
    n_neg = int(np.sum(pnl_df["daily_pnl"] < 0))
    win_rate = n_pos / n_days if n_days > 0 else 0.0

    summary_text = (
        f"回测区间 {pnl_df['date'].iloc[0].strftime('%Y-%m-%d')} ~ "
        f"{pnl_df['date'].iloc[-1].strftime('%Y-%m-%d')}（{n_days} 天），"
        f"累计收益 {total_ret:+.2%}，日胜率 {win_rate:.1%}。"
    )
    if best_month:
        summary_text += f" 最佳月 {best_month['month']}（{best_month['return']:+.2%}）"
    if worst_month:
        summary_text += f"，最差月 {worst_month['month']}（{worst_month['return']:+.2%}）。"
    summary_text += f" 连续最长盈利 {max_win_streak} 天，连续最长亏损 {max_loss_streak} 天。"

    return {
        "pnl_df": pnl_df,
        "monthly": monthly,
        "rolling": rolling,
        "best_day": best_day,
        "worst_day": worst_day,
        "best_month": best_month,
        "worst_month": worst_month,
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "summary_text": summary_text,
    }


def _empty_summary() -> Dict[str, Any]:
    return {
        "pnl_df": pd.DataFrame(), "monthly": pd.DataFrame(), "rolling": pd.DataFrame(),
        "best_day": None, "worst_day": None, "best_month": None, "worst_month": None,
        "max_win_streak": 0, "max_loss_streak": 0,
        "summary_text": "数据不足，无法生成绩效回顾",
    }


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("perf_test")

    # 模拟净值曲线（带趋势和噪音）
    np.random.seed(42)
    n = 250
    daily_rets = np.random.randn(n) * 0.01 + 0.0003
    net_curve = [100000.0]
    for r in daily_rets:
        net_curve.append(net_curve[-1] * (1 + r))
    dates = pd.date_range("2025-01-01", periods=n).strftime("%Y-%m-%d").tolist()
    dates = [dates[0]] + dates  # 多一个初始点

    pnl_df = build_pnl_calendar(net_curve, dates)
    log.info(f"逐日 P&L: {len(pnl_df)} 条")
    log.info(f"  首日: {pnl_df.iloc[0]['date']}, net={pnl_df.iloc[0]['net_worth']:.0f}")
    log.info(f"  末日: {pnl_df.iloc[-1]['date']}, net={pnl_df.iloc[-1]['net_worth']:.0f}")
    log.info(f"  累计收益: {pnl_df.iloc[-1]['cum_return']:.2%}")

    monthly = monthly_stats(pnl_df)
    log.info(f"\n月度统计: {len(monthly)} 个月")
    for _, m in monthly.iterrows():
        log.info(f"  {m['month_label']}: ret={m['total_return']:+.2%}, "
                 f"win={m['win_rate']:.0%}, dd={m['max_drawdown']:.2%}, sharpe={m['sharpe']:.1f}")

    rolling = rolling_metrics(pnl_df, window=30)
    log.info(f"\n滚动指标: {len(rolling)} 条")
    log.info(f"  末日滚动夏普: {rolling.iloc[-1]['rolling_sharpe']:.2f}")

    # 综合摘要
    detail = {"net_curve": net_curve}
    df_mock = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=n)})
    summary = performance_summary(detail, df_mock)
    log.info(f"\n摘要: {summary['summary_text']}")
    log.info(f"  最佳日: {summary['best_day']}")
    log.info(f"  最差日: {summary['worst_day']}")
    log.info(f"  最长连盈: {summary['max_win_streak']} 天")
    log.info(f"  最长连亏: {summary['max_loss_streak']} 天")
    log.info("\n=== performance.py 冒烟测试通过 ===")
