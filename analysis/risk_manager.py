"""风险管理模块

参考 KairoTrend 的 Risk Management 思路，把止损/止盈/仓位管理整合成一个
"交易结构计划"：输入当前价、ATR、账户本金、风险敞口比例 → 输出可直接执行的
止损价、止盈价、建议仓位（股数 / 资金占比）。

设计要点
--------
1. **ATR 动态止损**：用 Average True Range 衡量波动，止损 = 入场价 - k×ATR，
   波动大 → 止损放宽，避免被噪音洗出。
2. **多档止盈**：按盈亏比（R 倍数）给出 1R/2R/3R 三档止盈，适合分批止盈。
3. **仓位反推**：基于"单笔最大亏损 = 账户 × 风险比例"反推可买股数，
   从源头控制下行风险。
4. **支撑/阻力感知**：止损尽量放在关键支撑下方，止盈放在阻力附近，
   避免止损/止盈设在"噪音区"。
5. **凯利公式**：基于胜率和盈亏比数学反推最优仓位上限。
6. **分批建仓**：把总仓位拆成 2-3 批，降低择时风险。
7. **追踪止损**：盈利后止损动态上移，锁定浮盈。
8. **风险预警**：持仓盈亏监控 + 预警信号。

返回结构
--------
- ``compute_atr(df, n)``               : ATR 序列
- ``risk_plan(df, ...)``               : 完整交易结构计划 dict
- ``format_risk_plan(plan)``           : 文字摘要
- ``kelly_position(...)``              : 凯利公式最优仓位
- ``scaling_plan(...)``                : 分批建仓/减仓计划
- ``trailing_stop(...)``               : 追踪止损
- ``risk_alert(...)``                  : 风险预警
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. ATR 计算
# =========================================================================
def compute_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """计算 ATR（Average True Range，平均真实波幅）

    TR = max(
        high - low,
        abs(high - prev_close),
        abs(low  - prev_close)
    )
    ATR = Wilder 平滑后的 TR 均值。

    Parameters
    ----------
    df : DataFrame
        需含 high / low / close 列。
    n : int
        ATR 周期（默认 14，与 RSI 一致）。

    Returns
    -------
    pd.Series
        ATR 序列（与 df 等长）。
    """
    if df is None or df.empty or len(df) < 2:
        return pd.Series(dtype=float)

    required = {"high", "low", "close"}
    if not required.issubset(df.columns):
        return pd.Series(dtype=float)

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)

    # True Range 三选最大
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Wilder 平滑（与 RSI 一致，ewm alpha=1/n）
    atr = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    return atr.bfill().fillna(0.0)


# =========================================================================
# 2. 完整交易结构计划
# =========================================================================
def risk_plan(
    df: pd.DataFrame,
    entry_price: Optional[float] = None,
    account_size: float = 100_000.0,
    risk_pct: float = 0.01,
    atr_period: int = 14,
    atr_mult_stop: float = 1.5,
    rr_targets: Tuple[float, ...] = (1.0, 2.0, 3.0),
    direction: str = "long",
    support: Optional[float] = None,
    resistance: Optional[float] = None,
) -> Dict[str, Any]:
    """生成完整的交易结构计划（止损 / 止盈 / 仓位）

    Parameters
    ----------
    df : DataFrame
        需含 high/low/close 列（用于算 ATR）。
    entry_price : float, optional
        入场价。None 时用最新收盘价。
    account_size : float
        账户总资金（默认 10 万）。
    risk_pct : float
        单笔最大亏损占账户比例（默认 1%）。
    atr_period : int
        ATR 计算周期。
    atr_mult_stop : float
        止损 ATR 乘数（默认 1.5，即止损 = 入场 ± 1.5×ATR）。
    rr_targets : tuple
        止盈的盈亏比目标（默认 1R/2R/3R）。
    direction : str
        "long" 做多 / "short" 做空。
    support, resistance : float, optional
        支撑/阻力位。如提供，止损会参考支撑调整，止盈会参考阻力调整。

    Returns
    -------
    dict
        - entry, atr, stop_loss, take_profits
        - risk_per_share, shares, position_value, position_pct
        - max_loss, max_loss_pct
        - rr_ratios, support, resistance
        - rationale: 文字说明
    """
    if df is None or df.empty or len(df) < 5:
        return _empty_plan()

    atr_series = compute_atr(df, n=atr_period)
    atr_now = float(atr_series.iloc[-1]) if not atr_series.empty else 0.0

    if entry_price is None:
        entry_price = float(df["close"].iloc[-1])
    entry_price = float(entry_price)

    if atr_now <= 0 or entry_price <= 0:
        return _empty_plan()

    is_long = direction.lower() in ("long", "做多", "多")
    sign = 1.0 if is_long else -1.0

    # ---- 止损 ----
    raw_stop = entry_price - sign * atr_mult_stop * atr_now

    # 如果提供了支撑/阻力，止损放在支撑下方一点（做多）或阻力上方一点（做空）
    adjusted_by_support = False
    if is_long and support is not None and support > 0:
        # 止损取 max(原始止损, 支撑下方 0.5%)
        support_stop = support * 0.995
        if support_stop > raw_stop:
            raw_stop = support_stop
            adjusted_by_support = True
    elif (not is_long) and resistance is not None and resistance > 0:
        resistance_stop = resistance * 1.005
        if resistance_stop < raw_stop:
            raw_stop = resistance_stop
            adjusted_by_support = True

    stop_loss = round(raw_stop, 4)
    risk_per_share = abs(entry_price - stop_loss)
    if risk_per_share <= 0:
        return _empty_plan()

    # ---- 仓位反推 ----
    max_loss = account_size * risk_pct
    shares = int(max_loss / risk_per_share)
    position_value = shares * entry_price
    position_pct = position_value / account_size if account_size > 0 else 0.0

    # ---- 止盈（多档） ----
    take_profits: List[Dict[str, Any]] = []
    for rr in rr_targets:
        tp = entry_price + sign * rr * risk_per_share
        # 如果提供了阻力/支撑，止盈参考阻力（做多）或支撑（做空）
        # 注意：只有阻力在当前价上方（做多）或支撑在下方（做空）才有意义
        note = ""
        if is_long and resistance is not None and resistance > entry_price and tp > resistance:
            tp = resistance
            note = "（触及阻力，下调至此）"
        elif (not is_long) and support is not None and 0 < support < entry_price and tp < support:
            tp = support
            note = "（触及支撑，上调至此）"
        take_profits.append({
            "rr": rr,
            "price": round(tp, 4),
            "note": note,
        })

    # ---- 文字说明 ----
    rationale_parts: List[str] = [
        f"ATR({atr_period}) = {atr_now:.4f}，止损 = 入场 {'−' if is_long else '+'} {atr_mult_stop}×ATR",
    ]
    if adjusted_by_support:
        rationale_parts.append(
            f"止损已参考{'支撑' if is_long else '阻力'}位调整至 {stop_loss:.4f}"
        )
    rationale_parts.append(
        f"单笔最大亏损 {max_loss:.0f} 元（账户 {risk_pct:.1%}）"
        f"→ 可买 {shares} 股，占用资金 {position_pct:.1%}"
    )

    return {
        "entry": round(entry_price, 4),
        "atr": round(atr_now, 4),
        "atr_period": atr_period,
        "direction": "做多" if is_long else "做空",
        "stop_loss": stop_loss,
        "take_profits": take_profits,
        "risk_per_share": round(risk_per_share, 4),
        "shares": shares,
        "position_value": round(position_value, 2),
        "position_pct": round(position_pct, 4),
        "max_loss": round(max_loss, 2),
        "max_loss_pct": round(risk_pct, 4),
        "rr_ratios": list(rr_targets),
        "support": support,
        "resistance": resistance,
        "rationale": "；".join(rationale_parts),
    }


def _empty_plan() -> Dict[str, Any]:
    """数据不足时返回的空计划"""
    return {
        "entry": 0.0, "atr": 0.0, "atr_period": 14,
        "direction": "做多",
        "stop_loss": 0.0,
        "take_profits": [],
        "risk_per_share": 0.0,
        "shares": 0,
        "position_value": 0.0,
        "position_pct": 0.0,
        "max_loss": 0.0,
        "max_loss_pct": 0.0,
        "rr_ratios": [],
        "support": None,
        "resistance": None,
        "rationale": "数据不足，无法生成交易计划",
    }


# =========================================================================
# 3. 文字摘要
# =========================================================================
def format_risk_plan(plan: Dict[str, Any]) -> str:
    """格式化交易计划为文字摘要（供 dashboard 展示）"""
    if not plan or plan.get("entry", 0) == 0:
        return "⚠️ 数据不足，无法生成交易计划"

    lines = [
        f"📌 **{plan['direction']}** · 入场 {plan['entry']:.4f} · ATR({plan['atr_period']}) {plan['atr']:.4f}",
        "",
        f"| 项目 | 值 |",
        f"|---|---|",
        f"| 🛑 止损 | **{plan['stop_loss']:.4f}**（每股风险 {plan['risk_per_share']:.4f}）|",
    ]
    for tp in plan["take_profits"]:
        lines.append(f"| 🎯 止盈 {tp['rr']:.0f}R | {tp['price']:.4f}{tp['note']} |")
    lines.extend([
        f"| 📦 建议仓位 | {plan['shares']} 股 ≈ {plan['position_value']:.0f} 元（{plan['position_pct']:.1%}）|",
        f"| 💰 最大亏损 | {plan['max_loss']:.0f} 元（{plan['max_loss_pct']:.1%}）|",
        "",
        f"_{plan['rationale']}_",
    ])
    return "\n".join(lines)


# =========================================================================
# 4. 凯利公式最优仓位
# =========================================================================
def kelly_position(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    account_size: float = 100_000.0,
    kelly_fraction: float = 0.5,
    max_risk_pct: float = 0.05,
) -> Dict[str, Any]:
    """凯利公式计算最优仓位

    凯利公式：f* = (p × b - q) / b
    - p = 胜率
    - q = 1 - p = 败率
    - b = avg_win / avg_loss = 盈亏比
    - f* = 最优仓位比例（占账户资金）

    实践中用 kelly_fraction（半凯利）降低风险，并设 max_risk_pct 上限。

    Parameters
    ----------
    win_rate : float
        历史胜率（0~1）。
    avg_win : float
        平均每笔盈利金额（元）。
    avg_loss : float
        平均每笔亏损金额（元，正值）。
    account_size : float
        账户总资金。
    kelly_fraction : float
        凯利分数（0.5 = 半凯利，稳健；1.0 = 全凯利，激进）。
    max_risk_pct : float
        单笔最大风险占比上限（默认 5%），防止凯利值过大。

    Returns
    -------
    dict
        - kelly_full: 全凯利比例
        - kelly_used: 实际使用比例（半凯利 + 上限）
        - position_value: 建议投入资金
        - position_pct: 占账户比例
        - rationale: 文字说明
    """
    if win_rate <= 0 or win_rate >= 1:
        return _empty_kelly(win_rate, avg_win, avg_loss)
    if avg_loss <= 0:
        return _empty_kelly(win_rate, avg_win, avg_loss)

    p = win_rate
    q = 1.0 - p
    b = avg_win / avg_loss  # 盈亏比

    # 凯利公式: f* = (p*b - q) / b
    kelly_full = (p * b - q) / b

    # 边缘情况：凯利 ≤ 0 说明不该交易
    if kelly_full <= 0:
        return {
            "kelly_full": round(kelly_full, 4),
            "kelly_used": 0.0,
            "position_value": 0.0,
            "position_pct": 0.0,
            "win_rate": win_rate,
            "payoff_ratio": round(b, 4),
            "rationale": (
                f"凯利值 {kelly_full:.4f} ≤ 0：胜率 {win_rate:.1%} × 盈亏比 {b:.2f} "
                f"不足以覆盖亏损，不建议开仓"
            ),
        }

    # 半凯利 + 上限
    kelly_used = min(kelly_full * kelly_fraction, max_risk_pct)
    position_value = account_size * kelly_used

    rationale = (
        f"胜率 {win_rate:.1%}，盈亏比 {b:.2f} → "
        f"全凯利 {kelly_full:.1%}，半凯利（×{kelly_fraction}）= {kelly_full*kelly_fraction:.1%}，"
        f"上限 {max_risk_pct:.1%} → 实际使用 {kelly_used:.1%}"
    )

    return {
        "kelly_full": round(kelly_full, 4),
        "kelly_used": round(kelly_used, 4),
        "position_value": round(position_value, 2),
        "position_pct": round(kelly_used, 4),
        "win_rate": win_rate,
        "payoff_ratio": round(b, 4),
        "rationale": rationale,
    }


def _empty_kelly(win_rate: float, avg_win: float, avg_loss: float) -> Dict[str, Any]:
    return {
        "kelly_full": 0.0, "kelly_used": 0.0,
        "position_value": 0.0, "position_pct": 0.0,
        "win_rate": win_rate,
        "payoff_ratio": round(avg_win / avg_loss, 4) if avg_loss > 0 else 0.0,
        "rationale": "参数无效（胜率需在 0~1 之间，平均亏损需 > 0）",
    }


# =========================================================================
# 5. 分批建仓/减仓计划
# =========================================================================
def scaling_plan(
    total_shares: int,
    entry_price: float,
    stop_loss: float,
    n_batches: int = 3,
    direction: str = "long",
    batch_ratios: Optional[Tuple[float, ...]] = None,
) -> Dict[str, Any]:
    """分批建仓计划

    把总仓位拆成 n 批，每批在不同条件下进场，降低择时风险。

    常见策略：
    - 3 批：首仓 40% / 加仓 30% / 加仓 30%
    - 2 批：首仓 50% / 加仓 50%

    Parameters
    ----------
    total_shares : int
        总目标仓位（股数）。
    entry_price : float
        初始入场价。
    stop_loss : float
        止损价（首批建仓后即设止损）。
    n_batches : int
        分批次数（2 或 3）。
    direction : str
        "long" / "short"。
    batch_ratios : tuple, optional
        各批比例（默认 3 批 = (0.4, 0.3, 0.3)，2 批 = (0.5, 0.5)）。

    Returns
    -------
    dict
        - batches: list[dict]，每批 {batch_no, shares, ratio, entry_condition, stop_loss}
        - total_shares, avg_entry_estimate
        - rationale
    """
    if total_shares <= 0 or entry_price <= 0 or stop_loss <= 0:
        return {"batches": [], "total_shares": 0, "rationale": "参数无效"}

    is_long = direction.lower() in ("long", "做多", "多")

    # 默认比例
    if batch_ratios is None:
        if n_batches == 2:
            batch_ratios = (0.5, 0.5)
        elif n_batches == 3:
            batch_ratios = (0.4, 0.3, 0.3)
        else:
            batch_ratios = tuple(1.0 / n_batches for _ in range(n_batches))

    # 按比例分配股数（向下取整）
    batches: List[Dict[str, Any]] = []
    allocated = 0
    for i, ratio in enumerate(batch_ratios):
        batch_shares = int(total_shares * ratio)
        if i == len(batch_ratios) - 1:
            batch_shares = total_shares - allocated  # 最后一批补齐

        # 各批进场条件
        if i == 0:
            condition = f"立即建仓（当前价 {entry_price:.4f}）"
            batch_entry = entry_price
            batch_stop = stop_loss
        elif i == 1:
            # 第二批：价格回调至入场价附近（做多）或反弹至入场价附近（做空）
            pullback = entry_price * (1 - 0.005) if is_long else entry_price * (1 + 0.005)
            condition = f"回调至 {pullback:.4f} 附近加仓"
            batch_entry = pullback
            batch_stop = stop_loss
        else:
            # 第三批：突破首日高点后加仓
            breakout = entry_price * (1 + 0.01) if is_long else entry_price * (1 - 0.01)
            condition = f"突破 {breakout:.4f} 后加仓"
            batch_entry = breakout
            batch_stop = stop_loss

        batches.append({
            "batch_no": i + 1,
            "shares": batch_shares,
            "ratio": round(ratio, 4),
            "entry_price": round(batch_entry, 4),
            "entry_condition": condition,
            "stop_loss": round(batch_stop, 4),
            "risk_per_share": round(abs(batch_entry - batch_stop), 4),
            "max_loss": round(batch_shares * abs(batch_entry - batch_stop), 2),
        })
        allocated += batch_shares

    # 加权平均入场价
    total_value = sum(b["shares"] * b["entry_price"] for b in batches)
    avg_entry = total_value / total_shares if total_shares > 0 else entry_price

    return {
        "batches": batches,
        "total_shares": total_shares,
        "n_batches": n_batches,
        "direction": "做多" if is_long else "做空",
        "avg_entry_estimate": round(avg_entry, 4),
        "rationale": (
            f"分 {n_batches} 批建仓，首批 {batch_ratios[0]:.0%} 立即进场，"
            f"后续批次在回调/突破时加仓，降低择时风险"
        ),
    }


# =========================================================================
# 6. 追踪止损（Trailing Stop）
# =========================================================================
def trailing_stop(
    current_price: float,
    entry_price: float,
    highest_price: float,
    atr: float,
    direction: str = "long",
    atr_mult: float = 2.0,
    min_profit_to_activate: float = 0.01,
) -> Dict[str, Any]:
    """追踪止损（Trailing Stop）

    盈利达到一定阈值后激活，止损随价格创新高而动态上移，锁定浮盈。

    Parameters
    ----------
    current_price : float
        当前最新价。
    entry_price : float
        入场价。
    highest_price : float
        持仓期间最高价（做多）或最低价（做空）。
    atr : float
        当前 ATR 值。
    direction : str
        "long" / "short"。
    atr_mult : float
        追踪止损 ATR 乘数（默认 2.0，较宽以避免被洗出）。
    min_profit_to_activate : float
        激活追踪止损的最小盈利比例（默认 1%）。

    Returns
    -------
    dict
        - activated: 是否已激活
        - trailing_stop: 追踪止损价
        - locked_profit: 锁定的浮盈
        - locked_profit_pct: 锁定浮盈占入场价比例
        - signal: "持有" / "止损离场" / "未激活"
        - rationale
    """
    if current_price <= 0 or entry_price <= 0 or atr <= 0:
        return _empty_trailing()

    is_long = direction.lower() in ("long", "做多", "多")
    sign = 1.0 if is_long else -1.0

    # 当前盈亏比例
    profit_pct = (current_price - entry_price) / entry_price * sign
    activated = profit_pct >= min_profit_to_activate

    if not activated:
        return {
            "activated": False,
            "trailing_stop": None,
            "locked_profit": 0.0,
            "locked_profit_pct": 0.0,
            "current_profit_pct": round(profit_pct, 4),
            "signal": "未激活",
            "rationale": (
                f"当前盈利 {profit_pct:.2%}，未达激活阈值 {min_profit_to_activate:.2%}，"
                f"使用原始止损"
            ),
        }

    # 激活后：追踪止损 = 最高价 - atr_mult × ATR（做多）
    trailing = highest_price - sign * atr_mult * atr
    # 确保追踪止损不低于入场价（做多）或不高于入场价（做空）
    if is_long:
        trailing = max(trailing, entry_price)
    else:
        trailing = min(trailing, entry_price)

    # 锁定的浮盈
    locked_profit = (trailing - entry_price) * sign
    locked_profit_pct = locked_profit / entry_price

    # 信号
    if is_long and current_price <= trailing:
        signal = "止损离场"
    elif (not is_long) and current_price >= trailing:
        signal = "止损离场"
    else:
        signal = "持有"

    return {
        "activated": True,
        "trailing_stop": round(trailing, 4),
        "locked_profit": round(locked_profit, 4),
        "locked_profit_pct": round(locked_profit_pct, 4),
        "current_profit_pct": round(profit_pct, 4),
        "signal": signal,
        "rationale": (
            f"追踪止损已激活：止损 = 最高价 {highest_price:.4f} − {atr_mult}×ATR = {trailing:.4f}，"
            f"锁定浮盈 {locked_profit_pct:.2%}"
        ),
    }


def _empty_trailing() -> Dict[str, Any]:
    return {
        "activated": False, "trailing_stop": None,
        "locked_profit": 0.0, "locked_profit_pct": 0.0,
        "current_profit_pct": 0.0, "signal": "数据不足",
        "rationale": "参数无效",
    }


# =========================================================================
# 7. 风险预警
# =========================================================================
def risk_alert(
    current_price: float,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    position_shares: int,
    account_size: float = 100_000.0,
    direction: str = "long",
    atr: float = 0.0,
    trailing_stop_price: Optional[float] = None,
) -> Dict[str, Any]:
    """持仓风险预警

    实时监控持仓盈亏、止损距离、止盈距离，给出预警信号。

    Parameters
    ----------
    current_price : float
        当前价。
    entry_price : float
        入场价。
    stop_loss : float
        原始止损价。
    take_profit : float
        目标止盈价（1R 或主止盈）。
    position_shares : int
        持仓股数。
    account_size : float
        账户总资金。
    direction : str
        "long" / "short"。
    atr : float
        当前 ATR（用于判断"接近止损"的距离）。
    trailing_stop_price : float, optional
        追踪止损价（如已激活）。

    Returns
    -------
    dict
        - pnl: 浮动盈亏（元）
        - pnl_pct: 浮动盈亏比例
        - stop_distance: 距止损百分比
        - tp_distance: 距止盈百分比
        - risk_level: "低风险" / "中风险" / "高风险" / "危险"
        - alerts: list[str]，预警消息
        - active_stop: 当前生效的止损价
    """
    if current_price <= 0 or entry_price <= 0 or position_shares <= 0:
        return _empty_alert()

    is_long = direction.lower() in ("long", "做多", "多")
    sign = 1.0 if is_long else -1.0

    # 浮动盈亏
    pnl = (current_price - entry_price) * sign * position_shares
    pnl_pct = (current_price - entry_price) / entry_price * sign

    # 当前生效止损（追踪止损优先）
    active_stop = trailing_stop_price if trailing_stop_price else stop_loss

    # 距止损 / 止盈百分比
    stop_distance = (current_price - active_stop) / current_price * sign
    tp_distance = (take_profit - current_price) / current_price * sign

    # 风险等级
    alerts: List[str] = []
    if pnl < 0:
        # 亏损中
        loss_pct = abs(pnl_pct)
        if loss_pct > 0.03:
            risk_level = "危险"
            alerts.append(f"🚨 亏损 {loss_pct:.2%}，已超 3% 警戒线")
        elif loss_pct > 0.02:
            risk_level = "高风险"
            alerts.append(f"⚠️ 亏损 {loss_pct:.2%}，接近止损")
        elif loss_pct > 0.01:
            risk_level = "中风险"
            alerts.append(f"⚡ 亏损 {loss_pct:.2%}，注意风险")
        else:
            risk_level = "低风险"
    else:
        # 盈利中
        if pnl_pct > 0.03:
            risk_level = "低风险"
            alerts.append(f"✅ 盈利 {pnl_pct:.2%}，考虑移动止损锁定利润")
        else:
            risk_level = "低风险"

    # 接近止损预警
    if atr > 0 and stop_distance < atr / current_price:
        risk_level = "高风险"
        alerts.append(
            f"⚠️ 距止损仅 {stop_distance:.2%}（< 1 ATR），随时可能触发"
        )

    # 触及止损
    if is_long and current_price <= active_stop:
        risk_level = "危险"
        alerts.append(f"🚨 已触及止损 {active_stop:.4f}，应立即离场")
    elif (not is_long) and current_price >= active_stop:
        risk_level = "危险"
        alerts.append(f"🚨 已触及止损 {active_stop:.4f}，应立即离场")

    # 接近止盈
    if tp_distance > 0 and tp_distance < 0.01:
        alerts.append(f"🎯 接近止盈 {take_profit:.4f}（+{tp_distance:.2%}）")

    if not alerts:
        alerts.append("📊 持仓正常，无预警信号")

    return {
        "pnl": round(pnl, 2),
        "pnl_pct": round(pnl_pct, 4),
        "stop_distance": round(stop_distance, 4),
        "tp_distance": round(tp_distance, 4),
        "risk_level": risk_level,
        "alerts": alerts,
        "active_stop": round(active_stop, 4) if active_stop > 0 else None,
        "entry_price": entry_price,
        "current_price": current_price,
        "position_shares": position_shares,
    }


def _empty_alert() -> Dict[str, Any]:
    return {
        "pnl": 0.0, "pnl_pct": 0.0,
        "stop_distance": 0.0, "tp_distance": 0.0,
        "risk_level": "数据不足",
        "alerts": ["参数无效"],
        "active_stop": None,
    }


# =========================================================================
# 8. 组合级风险指标：VaR / CVaR / 压力测试
# =========================================================================
def portfolio_var(
    returns: pd.Series,
    confidence_level: float = 0.95,
    time_horizon_days: int = 1,
    method: str = "historical",
) -> Dict[str, Any]:
    """计算组合在给定置信水平下的在险价值（VaR）和条件 VaR（CVaR）

    VaR(Value at Risk)：在给定置信水平下，投资组合在特定时间段内
    可能遭受的最大损失。

    CVaR(Conditional VaR)：超过 VaR 阈值后的平均损失，
    衡量尾部风险（黑天鹅事件的预期损失）。

    Parameters
    ----------
    returns : pd.Series
        日收益率序列（小数形式，如 0.01 = 1%）。
    confidence_level : float, default 0.95
        置信水平（0.95 = 95%）。
    time_horizon_days : int, default 1
        时间跨度（天）。用于将日度 VaR 缩放。
    method : str, default "historical"
        计算方法：
        - "historical"：历史模拟法（直接用历史收益率分位数）
        - "parametric"：参数法（假设正态分布，用均值和方差计算）

    Returns
    -------
    dict
        - ``var``: 在险价值（绝对金额，负值表示损失）
        - ``var_pct``: VaR 占组合价值比例
        - ``cvar``: 条件 VaR（尾部平均损失）
        - ``cvar_pct``: CVaR 占比
        - ``method``: 使用的方法
    """
    if returns is None or len(returns) < 30:
        return _empty_var()

    rets = returns.dropna().astype(float)
    if len(rets) < 30:
        return _empty_var()

    # 缩放因子
    scale = np.sqrt(time_horizon_days)
    alpha = 1.0 - confidence_level

    if method == "parametric":
        # 参数法：假设收益率服从正态分布
        mu = float(rets.mean())
        sigma = float(rets.std())
        if sigma <= 0:
            return _empty_var()
        # VaR = -(μ - z * σ) * V，z 为标准正态分位数
        z = np.percentile(np.random.standard_normal(100000), alpha * 100)
        var_1d = -(mu + z * sigma)
        # CVaR：尾部条件期望
        tail_rets = rets[rets <= np.percentile(rets, alpha * 100)]
        cvar_1d = float(-tail_rets.mean()) if len(tail_rets) > 0 else var_1d
    else:
        # 历史模拟法
        var_1d = float(-np.percentile(rets, alpha * 100))
        tail_threshold = np.percentile(rets, alpha * 100)
        tail_rets = rets[rets <= tail_threshold]
        cvar_1d = float(-tail_rets.mean()) if len(tail_rets) > 0 else var_1d

    # 缩放至目标时间跨度
    var = var_1d * scale
    cvar = cvar_1d * scale

    return {
        "var": -var,
        "var_pct": -var,
        "cvar": -cvar,
        "cvar_pct": -cvar,
        "method": method,
        "confidence_level": confidence_level,
        "time_horizon_days": time_horizon_days,
    }


def _empty_var() -> Dict[str, Any]:
    return {
        "var": 0.0, "var_pct": 0.0,
        "cvar": 0.0, "cvar_pct": 0.0,
        "method": "historical",
        "confidence_level": 0.95,
        "time_horizon_days": 1,
    }


def stress_test(
    portfolio_value: float,
    holdings: Dict[str, float],
    dfs: Dict[str, pd.DataFrame],
    shock_scenarios: Optional[List[Dict[str, Any]]] = None,
    col: str = "close",
) -> Dict[str, Any]:
    """压力测试：模拟极端市场情景下的组合损失

    预设情景包括：
    1. 2008 年金融危机级下跌（全市场 -20%）
    2. 2020 年疫情级下跌（宽基 -15%，科技 -25%）
    3. 2015 年股灾级下跌（全市场 -30%）
    4. 温和调整（-5%）
    5. 历史最大回撤重演

    用户也可自定义情景。

    Parameters
    ----------
    portfolio_value : float
        当前组合总市值。
    holdings : dict[str, float]
        ``{ETF代码: 持仓权重}`` 字典（权重和为 1）。
    dfs : dict[str, DataFrame]
        ETF 历史数据。
    shock_scenarios : list[dict], optional
        自定义压力情景列表。每项包含：
        - ``name``: 情景名称
        - ``shocks``: ``{ETF代码: 冲击幅度}`` 字典（如 -0.15 = -15%）
        - ``description``: 情景描述
    col : str, default "close"
        价格列。

    Returns
    -------
    dict
        - ``scenarios``: 各情景的损失详情
        - ``worst_scenario``: 最严重情景
        - ``max_loss_pct``: 最大损失比例
        - ``summary``: 文字摘要
    """
    if portfolio_value <= 0 or not holdings:
        return _empty_stress()

    # 默认情景
    default_scenarios = [
        {
            "name": "🛡️ 温和调整",
            "shocks": "uniform",
            "description": "市场温和回调 5%，模拟日常波动加剧",
            "magnitude": -0.05,
        },
        {
            "name": "⚡ 中等冲击",
            "shocks": "uniform",
            "description": "市场下跌 10%，模拟典型调整行情",
            "magnitude": -0.10,
        },
        {
            "name": "🚨 金融危机级",
            "shocks": "differentiated",
            "description": "宽基 -15%，行业 ETF -20%，模拟 2008 年式下跌",
            "magnitude_broad": -0.15,
            "magnitude_sector": -0.20,
        },
        {
            "name": "💥 极端股灾",
            "shocks": "differentiated",
            "description": "宽基 -25%，行业 ETF -35%，模拟 2015 年式暴跌",
            "magnitude_broad": -0.25,
            "magnitude_sector": -0.35,
        },
    ]

    # 计算每只 ETF 的历史最大回撤（用于历史重演情景）
    historical_max_dds: Dict[str, float] = {}
    for code, df in dfs.items():
        if df is None or df.empty or len(df) < 30:
            historical_max_dds[code] = -0.10  # 默认
            continue
        prices = df[col].astype(float)
        cummax = prices.cummax()
        drawdowns = prices / cummax - 1.0
        historical_max_dds[code] = float(drawdowns.min())

    scenarios_results: List[Dict[str, Any]] = []

    # 处理默认情景
    for scenario in default_scenarios:
        name = scenario["name"]
        desc = scenario["description"]

        if scenario["shocks"] == "uniform":
            # 均匀冲击
            shocks = {code: scenario["magnitude"] for code in holdings}
        else:
            # 差异化冲击（宽基 vs 行业）
            shocks = {}
            for code in holdings:
                # 简单判断：名称含 300/500/50 等宽基 ETF 用较小冲击
                code_str = str(code)
                if "300" in code_str or "500" in code_str[:3] or "50" == code_str[-2:]:
                    shocks[code] = scenario["magnitude_broad"]
                else:
                    shocks[code] = scenario["magnitude_sector"]

        # 计算组合损失
        loss = 0.0
        loss_breakdown: Dict[str, float] = {}
        for code, weight in holdings.items():
            shock = shocks.get(code, -0.05)
            contrib = weight * shock
            loss += contrib
            loss_breakdown[code] = contrib

        loss_amount = loss * portfolio_value
        new_value = portfolio_value + loss_amount

        scenarios_results.append({
            "name": name,
            "description": desc,
            "loss_pct": loss,
            "loss_amount": loss_amount,
            "new_value": new_value,
            "breakdown": loss_breakdown,
        })

    # 历史最大回撤重演情景
    hist_loss = 0.0
    hist_breakdown: Dict[str, float] = {}
    for code, weight in holdings.items():
        max_dd = historical_max_dds.get(code, -0.10)
        contrib = weight * max_dd
        hist_loss += contrib
        hist_breakdown[code] = contrib

    scenarios_results.append({
        "name": "📊 历史最大回撤重演",
        "description": "每只 ETF 按其历史最大回撤幅度同时下跌",
        "loss_pct": hist_loss,
        "loss_amount": hist_loss * portfolio_value,
        "new_value": portfolio_value + hist_loss * portfolio_value,
        "breakdown": hist_breakdown,
    })

    # 处理自定义情景
    if shock_scenarios:
        for scenario in shock_scenarios:
            name = scenario.get("name", "自定义情景")
            desc = scenario.get("description", "")
            custom_shocks = scenario.get("shocks", {})

            loss = 0.0
            loss_breakdown = {}
            for code, weight in holdings.items():
                shock = custom_shocks.get(code, -0.05)
                contrib = weight * shock
                loss += contrib
                loss_breakdown[code] = contrib

            scenarios_results.append({
                "name": name,
                "description": desc,
                "loss_pct": loss,
                "loss_amount": loss * portfolio_value,
                "new_value": portfolio_value + loss * portfolio_value,
                "breakdown": loss_breakdown,
            })

    # 找出最严重情景
    if scenarios_results:
        worst = min(scenarios_results, key=lambda s: s["loss_pct"])
        max_loss = worst["loss_pct"]
    else:
        worst = None
        max_loss = 0.0

    # 文字摘要
    loss_level = "低" if max_loss > -0.05 else "中" if max_loss > -0.15 else "高" if max_loss > -0.25 else "极端"

    return {
        "scenarios": scenarios_results,
        "worst_scenario": worst,
        "max_loss_pct": max_loss,
        "loss_level": loss_level,
        "portfolio_value": portfolio_value,
        "summary": (
            f"在 {len(scenarios_results)} 个压力情景下，"
            f"组合最大可能损失 {max_loss:+.2%}（极端{loss_level}级），"
            f"最严重情景：{worst['name'] if worst else 'N/A'}。"
            f"建议保持 {abs(max_loss):.0%} 以上的流动性储备。"
        ),
    }


def _empty_stress() -> Dict[str, Any]:
    return {
        "scenarios": [],
        "worst_scenario": None,
        "max_loss_pct": 0.0,
        "loss_level": "N/A",
        "portfolio_value": 0.0,
        "summary": "数据不足，无法执行压力测试",
    }


# =========================================================================
# 9. 蒙特卡洛模拟
# =========================================================================
def monte_carlo_simulation(
    net_curve: List[float],
    n_simulations: int = 10000,
    horizon_days: int = 252,
    initial_capital: float = 100_000.0,
    confidence_levels: List[float] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """蒙特卡洛模拟：检验策略在随机扰动下的鲁棒性

    基于历史净值曲线估计收益分布，通过 Bootstrap 方法生成大量
    模拟路径，评估策略在未来一段时间内的表现分位数。

    Args:
        net_curve: 历史净值曲线
        n_simulations: 模拟路径数
        horizon_days: 模拟期限（交易日）
        initial_capital: 初始资金
        confidence_levels: 置信水平列表
        seed: 随机种子

    Returns:
        模拟结果字典，包含分位数路径、统计摘要等
    """
    if confidence_levels is None:
        confidence_levels = [0.05, 0.25, 0.50, 0.75, 0.95]

    if len(net_curve) < 60:
        return {
            "error": "数据不足",
            "message": "净值曲线至少需要 60 个数据点",
        }

    returns = np.diff(net_curve) / net_curve[:-1]
    mu = np.mean(returns)
    sigma = np.std(returns)

    rng = np.random.RandomState(seed)

    simulated_paths = np.zeros((n_simulations, horizon_days + 1))
    simulated_paths[:, 0] = initial_capital

    for t in range(horizon_days):
        random_returns = rng.normal(mu, sigma, n_simulations)
        simulated_paths[:, t + 1] = simulated_paths[:, t] * (1 + random_returns)

    final_values = simulated_paths[:, -1]
    final_returns = (final_values - initial_capital) / initial_capital

    percentiles = {}
    for cl in confidence_levels:
        pct = float(np.percentile(final_returns, cl * 100))
        percentiles[f"{cl:.0%}"] = {
            "return": pct,
            "value": initial_capital * (1 + pct),
        }

    var_95 = float(np.percentile(final_returns, 5))
    cvar_95 = float(np.mean(final_returns[final_returns <= var_95]))

    mean_final = float(np.mean(final_returns))
    std_final = float(np.std(final_returns))
    sharpe = mean_final / std_final if std_final > 0 else 0

    max_drawdowns = np.zeros(n_simulations)
    for i in range(n_simulations):
        cum_max = np.maximum.accumulate(simulated_paths[i])
        drawdowns = (simulated_paths[i] - cum_max) / cum_max
        max_drawdowns[i] = float(np.min(drawdowns))

    median_mdd = float(np.median(max_drawdowns))
    p95_mdd = float(np.percentile(max_drawdowns, 5))

    paths_for_plot = []
    n_plot = min(n_simulations, 100)
    indices = np.linspace(0, n_simulations - 1, n_plot, dtype=int)
    for idx in indices:
        paths_for_plot.append(simulated_paths[idx].tolist())

    time_axis = list(range(horizon_days + 1))

    return {
        "n_simulations": n_simulations,
        "horizon_days": horizon_days,
        "initial_capital": initial_capital,
        "percentiles": percentiles,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "mean_return": mean_final,
        "std_return": std_final,
        "sharpe_ratio": sharpe,
        "median_max_drawdown": median_mdd,
        "p95_max_drawdown": p95_mdd,
        "simulated_paths": paths_for_plot,
        "time_axis": time_axis,
        "summary": (
            f"蒙特卡洛模拟 ({n_simulations} 路径, {horizon_days} 天)\n"
            f"  95% VaR: {var_95:.2%} | 95% CVaR: {cvar_95:.2%}\n"
            f"  期望收益: {mean_final:.2%} | 夏普: {sharpe:.3f}\n"
            f"  中位最大回撤: {median_mdd:.2%} | 95%分位回撤: {p95_mdd:.2%}"
        ),
    }


def _empty_monte_carlo() -> Dict[str, Any]:
    return {
        "n_simulations": 0,
        "horizon_days": 0,
        "percentiles": {},
        "var_95": 0.0,
        "cvar_95": 0.0,
        "mean_return": 0.0,
        "sharpe_ratio": 0.0,
        "error": "未执行模拟",
    }


# =========================================================================
# 10. ATR 动态仓位管理
# =========================================================================
def atr_position_sizing(
    dfs: Dict[str, pd.DataFrame],
    total_capital: float = 100_000.0,
    max_portfolio_atr: float = 0.02,
    atr_period: int = 14,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    target_vol: float = 0.15,
    col: str = "close",
) -> Dict[str, Any]:
    """ATR 动态仓位管理：基于波动率调整资产配置

    核心思想：高波动资产降低仓位，低波动资产提高仓位，使组合的
    波动贡献更加均衡。同时控制组合整体 ATR 暴露。

    Args:
        dfs: ETF 代码 -> DataFrame 映射
        total_capital: 总资金
        max_portfolio_atr: 组合最大 ATR 限制
        atr_period: ATR 计算周期
        min_weight: 单资产最小权重
        max_weight: 单资产最大权重
        target_vol: 目标年化波动率
        col: 价格列名

    Returns:
        仓位管理结果字典
    """
    codes = list(dfs.keys())
    if len(codes) < 2:
        return {
            "error": "ETF 数量不足",
            "message": "至少需要 2 只 ETF 进行仓位管理",
        }

    atr_values = {}
    atr_pcts = {}
    prices = {}

    for code in codes:
        df = dfs[code]
        if df is None or df.empty or len(df) < atr_period + 10:
            return {
                "error": f"ETF {code} 数据不足",
                "message": f"每只 ETF 至少需要 {atr_period + 10} 个交易日数据",
            }

        atr_series = compute_atr(df, n=atr_period)
        if atr_series.empty:
            return {
                "error": f"ETF {code} ATR 计算失败",
                "message": "ATR 计算需要 high/low/close 列",
            }

        current_atr = float(atr_series.iloc[-1])
        current_price = float(df[col].iloc[-1])
        atr_pct = current_atr / current_price

        atr_values[code] = current_atr
        atr_pcts[code] = atr_pct
        prices[code] = current_price

    avg_atr_pct = np.mean(list(atr_pcts.values()))
    inverse_atr = {}
    for code in codes:
        inverse_atr[code] = 1.0 / max(atr_pcts[code], 1e-8)

    total_inverse = sum(inverse_atr.values())
    raw_weights = {code: inv / total_inverse for code, inv in inverse_atr.items()}

    vol_adjusted_weights = {}
    portfolio_vol = 0
    for code in codes:
        atr_vol = atr_pcts[code] * np.sqrt(252)
        if target_vol > 0 and atr_vol > 0:
            vol_scaling = target_vol / atr_vol
        else:
            vol_scaling = 1.0
        raw = raw_weights[code]
        adjusted = raw * vol_scaling
        vol_adjusted_weights[code] = max(adjusted, 0)
        portfolio_vol += adjusted * atr_vol

    total_weight = sum(vol_adjusted_weights.values())
    final_weights = {}
    for code in codes:
        w = vol_adjusted_weights[code] / total_weight if total_weight > 0 else 1.0 / len(codes)
        w = np.clip(w, min_weight, max_weight)
        final_weights[code] = float(w)

    total_w = sum(final_weights.values())
    if total_w > 0:
        final_weights = {code: w / total_w for code, w in final_weights.items()}

    portfolio_atr = sum(final_weights[code] * atr_pcts[code] for code in codes)
    scale_factor = 1.0
    if portfolio_atr > max_portfolio_atr:
        scale_factor = max_portfolio_atr / portfolio_atr

    positions = {}
    for code in codes:
        target_weight = final_weights[code] * scale_factor
        position_value = total_capital * target_weight
        shares = position_value / prices[code] if prices[code] > 0 else 0
        positions[code] = {
            "target_weight": target_weight,
            "position_value": position_value,
            "shares": shares,
            "current_atr": atr_values[code],
            "atr_pct": atr_pcts[code],
            "vol_rank": "高" if atr_pcts[code] > avg_atr_pct * 1.2 else "低" if atr_pcts[code] < avg_atr_pct * 0.8 else "中",
        }

    sorted_positions = sorted(positions.items(), key=lambda x: x[1]["target_weight"], reverse=True)

    return {
        "total_capital": total_capital,
        "target_vol": target_vol,
        "max_portfolio_atr": max_portfolio_atr,
        "portfolio_atr": portfolio_atr,
        "scale_factor": scale_factor,
        "positions": positions,
        "sorted_positions": sorted_positions,
        "avg_atr_pct": avg_atr_pct,
        "summary": (
            "ATR 动态仓位管理\n"
            f"  组合 ATR: {portfolio_atr:.2%} (上限 {max_portfolio_atr:.2%}, 缩放 {scale_factor:.2f}x)\n"
            f"  平均 ATR%: {avg_atr_pct:.2%} | 目标年化波动: {target_vol:.0%}\n"
            + "  建议配置: " + ", ".join([f"{code}={p['target_weight']:.0%}" for code, p in sorted_positions if p['target_weight'] > 0.01])
        ),
    }


def _empty_atr_position() -> Dict[str, Any]:
    return {
        "total_capital": 0.0,
        "portfolio_atr": 0.0,
        "scale_factor": 1.0,
        "positions": {},
        "error": "未执行仓位管理",
    }


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("risk_test")

    # 合成数据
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

    plan = risk_plan(df, account_size=100_000, risk_pct=0.01, direction="long",
                     support=9.5, resistance=10.5)
    log.info("\n" + format_risk_plan(plan))

    # 凯利公式
    kelly = kelly_position(win_rate=0.55, avg_win=300, avg_loss=200,
                           account_size=100_000, kelly_fraction=0.5)
    log.info(f"\n凯利公式: 全凯利 {kelly['kelly_full']:.1%}, "
             f"半凯利 {kelly['kelly_used']:.1%}, "
             f"仓位 {kelly['position_value']:.0f} 元")
    log.info(f"  {kelly['rationale']}")

    # 分批建仓
    scaling = scaling_plan(total_shares=plan["shares"],
                          entry_price=plan["entry"],
                          stop_loss=plan["stop_loss"],
                          n_batches=3, direction="long")
    log.info(f"\n分批建仓: {scaling['n_batches']} 批, "
             f"均价 {scaling['avg_entry_estimate']:.4f}")
    for b in scaling["batches"]:
        log.info(f"  批次{b['batch_no']}: {b['shares']} 股 ({b['ratio']:.0%}) "
                 f"@ {b['entry_price']:.4f}, {b['entry_condition']}")

    # 追踪止损
    ts = trailing_stop(current_price=plan["entry"] * 1.03,
                       entry_price=plan["entry"],
                       highest_price=plan["entry"] * 1.04,
                       atr=plan["atr"], direction="long")
    log.info(f"\n追踪止损: activated={ts['activated']}, "
             f"stop={ts['trailing_stop']}, "
             f"locked={ts['locked_profit_pct']:.2%}, signal={ts['signal']}")

    # 风险预警
    alert = risk_alert(current_price=plan["entry"] * 0.98,
                       entry_price=plan["entry"],
                       stop_loss=plan["stop_loss"],
                       take_profit=plan["take_profits"][0]["price"] if plan["take_profits"] else plan["entry"],
                       position_shares=plan["shares"],
                       direction="long", atr=plan["atr"])
    log.info(f"\n风险预警: {alert['risk_level']}, "
             f"pnl={alert['pnl']:.0f} ({alert['pnl_pct']:.2%})")
    for a in alert["alerts"]:
        log.info(f"  {a}")

    log.info("\n=== risk_manager.py 冒烟测试通过 ===")
