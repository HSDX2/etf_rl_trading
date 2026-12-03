"""多时间框架分析模块

将日线数据通过 resample 转换为周线、月线，评估各周期趋势，
并检测多周期共振（多周期同向 = 强信号）。

设计要点
--------
1. **本地周期转换**：不依赖额外数据源，直接用日线 resample 生成周/月线
2. **趋势评估**：基于 MA、RSI、近期涨跌幅给出趋势方向和强度
3. **共振检测**：三周期一致看涨/看跌时给强信号，分歧时给警示
4. **零额外网络调用**：纯本地计算，毫秒级响应

返回结构
--------
- ``resample_ohlcv(df, freq)`` : 周期转换
- ``assess_trend(df, ...)``     : 单周期趋势评估，返回 dict
- ``multi_timeframe_analysis(df)`` : 三周期整体分析，返回结构化 dict
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 周期转换
# =========================================================================
# pandas resample 频率别名
FREQ_WEEKLY = "W"    # 周线（按周结束聚合）
FREQ_MONTHLY = "ME"  # 月线（Month End，新版 pandas 已弃用 'M'）


def resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """将日线 K 线 resample 到周线或月线

    Parameters
    ----------
    df : DataFrame
        需含 date/open/high/low/close/volume 列。
    freq : str
        ``"W"`` 周线 / ``"M"`` 月线。

    Returns
    -------
    DataFrame
        重采样后的 OHLCV + 重新计算的 MA5/MA20/RSI。
    """
    if df.empty or freq not in (FREQ_WEEKLY, FREQ_MONTHLY):
        return df.iloc[0:0].copy()

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    # 只对存在的列做聚合（amount 可能缺失）
    if "amount" in df.columns:
        agg["amount"] = "sum"

    out = df.resample(freq).agg(agg).dropna(subset=["close"]).reset_index()

    # 重计算技术指标（用 resample 后的收盘价）
    out["ma5"] = out["close"].rolling(window=5, min_periods=1).mean()
    out["ma20"] = out["close"].rolling(window=20, min_periods=1).mean()

    # RSI(14) 复用 Wilder 平滑（与日线一致）
    out["rsi"] = _compute_rsi(out["close"], period=14)

    return out


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """标准 Wilder RSI（复用统一指标库保持一致口径）"""
    from analysis.factors.indicators import rsi
    return rsi(series, period=period)


# =========================================================================
# 2. 单周期趋势评估
# =========================================================================
def assess_trend(df: pd.DataFrame, period_name: str = "") -> Dict[str, Any]:
    """评估单个时间框架的趋势

    Returns
    -------
    dict
        - direction: "看涨" / "看跌" / "震荡"
        - strength:  0~1 强度
        - close:     最新收盘
        - ma5, ma20: 均线值
        - rsi:       RSI
        - ret_period: 近 N 周期涨跌幅
        - above_ma5, above_ma20: 价格相对均线位置
    """
    if df is None or len(df) < 5:
        return {
            "period": period_name, "direction": "数据不足", "strength": 0.0,
            "close": 0.0, "ma5": 0.0, "ma20": 0.0, "rsi": 50.0,
            "ret_period": 0.0, "above_ma5": False, "above_ma20": False,
        }

    latest = df.iloc[-1]
    close = float(latest["close"])
    ma5 = float(latest.get("ma5", close))
    ma20 = float(latest.get("ma20", close))
    rsi = float(latest.get("rsi", 50.0))

    # 近 5 周期涨跌幅
    lookback = min(5, len(df) - 1)
    if lookback >= 1 and float(df.iloc[-1 - lookback]["close"]) > 0:
        ret_period = close / float(df.iloc[-1 - lookback]["close"]) - 1.0
    else:
        ret_period = 0.0

    above_ma5 = close > ma5
    above_ma20 = close > ma20

    # 趋势方向判定（多因子综合）
    score = 0  # 范围 [-3, 3]
    if above_ma5: score += 1
    if above_ma20: score += 1
    if rsi > 50: score += 1
    elif rsi < 50: score -= 1
    if ret_period > 0.02: score += 1
    elif ret_period < -0.02: score -= 1

    if score >= 2:
        direction = "看涨"
    elif score <= -2:
        direction = "看跌"
    else:
        direction = "震荡"

    # 强度：0~1，基于价格偏离 MA20 的幅度
    if ma20 > 0:
        dev = abs(close - ma20) / ma20
        strength = min(dev * 20, 1.0)  # 5% 偏离映射到强度 1.0
    else:
        strength = 0.0

    return {
        "period": period_name,
        "direction": direction,
        "strength": float(strength),
        "close": close,
        "ma5": ma5,
        "ma20": ma20,
        "rsi": rsi,
        "ret_period": float(ret_period),
        "above_ma5": above_ma5,
        "above_ma20": above_ma20,
    }


# =========================================================================
# 3. 多周期共振分析
# =========================================================================
def multi_timeframe_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """多时间框架分析：日线/周线/月线趋势对齐

    Returns
    -------
    dict
        - daily / weekly / monthly: 各自趋势 dict
        - alignment: 一致看涨 / 一致看跌 / 震荡 / 分歧
        - bias_score: -3~3
        - recommendation: 文字建议
    """
    daily_df = df.copy()
    weekly_df = resample_ohlcv(df, FREQ_WEEKLY)
    monthly_df = resample_ohlcv(df, FREQ_MONTHLY)

    daily = assess_trend(daily_df, "日线")
    weekly = assess_trend(weekly_df, "周线")
    monthly = assess_trend(monthly_df, "月线")

    # 趋势计数
    directions = [daily["direction"], weekly["direction"], monthly["direction"]]
    bull = directions.count("看涨")
    bear = directions.count("看跌")
    sideways = directions.count("震荡")

    # 整体倾向
    if bull >= 2:
        alignment = "一致看涨"
        bias_score = bull
        if bull == 3:
            rec = "三周期共振看涨，趋势强劲，可考虑逢低做多"
        else:
            rec = "多数周期看涨，趋势偏多，注意短期回调"
    elif bear >= 2:
        alignment = "一致看跌"
        bias_score = -bear
        if bear == 3:
            rec = "三周期共振看跌，趋势强劲，建议观望或减仓"
        else:
            rec = "多数周期看跌，趋势偏空，等待企稳信号"
    elif sideways >= 2:
        alignment = "整体震荡"
        bias_score = 0
        rec = "三周期均显示震荡，无明确方向，适合区间操作"
    else:
        alignment = "周期分歧"
        bias_score = bull - bear
        rec = "多周期趋势不一致，方向不明，建议减仓观望"

    return {
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
        "alignment": alignment,
        "bias_score": bias_score,
        "recommendation": rec,
        "n_bull": bull,
        "n_bear": bear,
        "n_sideways": sideways,
    }


# =========================================================================
# 4. 摘要生成
# =========================================================================
def mtf_summary(mtf: Dict[str, Any]) -> str:
    """生成多时间框架分析的文字摘要（供 dashboard 展示）"""
    align = mtf["alignment"]
    if "看涨" in align:
        head = f"🟢 **{align}**"
    elif "看跌" in align:
        head = f"🔴 **{align}**"
    elif "震荡" in align:
        head = f"⚪ **{align}**"
    else:
        head = f"🟡 **{align}**"

    lines = [head, "", mtf["recommendation"], ""]
    lines.append("| 周期 | 方向 | 收盘 | RSI | 近5周期涨跌 |")
    lines.append("|---|---|---|---|---|")
    for label, key in [("日线", "daily"), ("周线", "weekly"), ("月线", "monthly")]:
        t = mtf[key]
        icon = "🟢" if t["direction"] == "看涨" else ("🔴" if t["direction"] == "看跌" else "⚪")
        lines.append(
            f"| {label} | {icon} {t['direction']} | {t['close']:.3f} | "
            f"{t['rsi']:.1f} | {t['ret_period']:+.2%} |"
        )
    return "\n".join(lines)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("mtf_test")

    # 构造带趋势的合成数据
    np.random.seed(42)
    n = 500
    close = np.cumprod(1 + np.random.randn(n) * 0.01 + 0.001) * 10
    high = close * (1 + np.abs(np.random.randn(n)) * 0.005)
    low = close * (1 - np.abs(np.random.randn(n)) * 0.005)
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close, "high": high, "low": low,
        "close": close, "volume": np.random.randint(1e6, 1e7, n),
    })
    log.info(f"合成数据: {len(df)} 条")

    mtf = multi_timeframe_analysis(df)
    log.info("\n" + mtf_summary(mtf))
    log.info(f"bias_score: {mtf['bias_score']}, n_bull={mtf['n_bull']}, n_bear={mtf['n_bear']}, n_sideways={mtf['n_sideways']}")
    log.info("=== multi_timeframe.py 冒烟测试通过 ===")
