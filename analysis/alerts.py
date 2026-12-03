"""智能盯盘 · 条件预警模块

借鉴 KairoTrend / TradingView Alerts / 同花顺条件预警 的思路，
把已有的 8 个分析模块（形态/多时间框架/资金流/支撑阻力/风险/AI报告/绩效/多标的对比）
产生的信号统一汇总成一个「预警中心」，让用户一眼看到当前市场触发了哪些条件。

设计要点
--------
1. **复用而非重算**：本模块只做「信号聚合 + 阈值判断」，不重新计算指标。
   所有底层指标仍由原模块计算，避免重复造轮子。
2. **可配置**：每类预警的阈值都可配置（``AlertConfig``），默认值贴近实战。
3. **分级**：紧急 / 警告 / 关注 / 提示 四级，用颜色区分。
4. **可解释**：每条预警附「原因 + 建议操作」，不是黑盒。

预警类型
--------
- 价格类：突破阻力 / 跌破支撑 / 创新高 / 创新低 / 大涨 / 大跌
- 均线类：金叉 / 死叉 / 站上 MA20 / 跌破 MA20
- RSI 类：超买 / 超卖
- 量能类：放量 / 缩量
- 形态类：看涨形态 / 看跌形态
- 多时间框架类：多周期共振看涨 / 看跌
- 资金流向类：净流入 / 净流出
- 综合评分类：强烈看多 / 强烈看空

主要接口
--------
- :func:`scan_alerts`         扫描所有预警条件，返回触发的预警列表
- :func:`summarize_alerts`    把预警列表汇总成统计 dict
- :func:`format_alerts_html`  格式化为 HTML 卡片（供 Streamlit 展示）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 预警级别与类型定义
# =========================================================================
# 预警级别（从高到低）
LEVEL_URGENT = "紧急"    # 🔴 立即关注，可能需要操作
LEVEL_WARN = "警告"      # 🟡 接近阈值或风险升高
LEVEL_WATCH = "关注"     # 🟢 出现机会信号
LEVEL_INFO = "提示"      # 🔵 信息性提示

# 级别对应的 emoji 和颜色（供前端使用）
LEVEL_META: Dict[str, Dict[str, str]] = {
    LEVEL_URGENT: {"emoji": "🔴", "color": "#dc2626", "weight": 4},
    LEVEL_WARN:   {"emoji": "🟡", "color": "#d97706", "weight": 3},
    LEVEL_WATCH:  {"emoji": "🟢", "color": "#16a34a", "weight": 2},
    LEVEL_INFO:   {"emoji": "🔵", "color": "#2563eb", "weight": 1},
}


@dataclass
class Alert:
    """单条预警

    Attributes
    ----------
    type : str
        预警类型标识（如 ``"MA_GOLDEN_CROSS"``）。
    level : str
        预警级别（紧急/警告/关注/提示）。
    title : str
        预警标题（简短，如「MA5/MA20 金叉」）。
    message : str
        详细说明（含数值）。
    suggestion : str
        建议操作。
    value : float, optional
        触发该预警的关键数值（供排序/展示）。
    """
    type: str
    level: str
    title: str
    message: str
    suggestion: str
    value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """转为 dict（方便序列化）"""
        return {
            "type": self.type,
            "level": self.level,
            "emoji": LEVEL_META[self.level]["emoji"],
            "title": self.title,
            "message": self.message,
            "suggestion": self.suggestion,
            "value": self.value,
        }


@dataclass
class AlertConfig:
    """预警阈值配置

    所有阈值都有合理默认值，用户可在 dashboard 调整。
    设为 None 表示禁用该类预警。
    """
    # 价格类
    price_surge_pct: Optional[float] = 0.03       # 单日涨幅 > 3% 触发「大涨」
    price_plunge_pct: Optional[float] = -0.03     # 单日跌幅 > 3% 触发「大跌」
    new_high_days: Optional[int] = 60             # 创 N 日新高
    new_low_days: Optional[int] = 60              # 创 N 日新低
    sr_break_pct: Optional[float] = 0.005         # 突破/跌破支撑阻力位的阈值（0.5%）

    # 均线类
    ma_short: int = 5                              # 短周期均线
    ma_long: int = 20                              # 长周期均线

    # RSI 类
    rsi_overbought: Optional[float] = 70.0        # RSI 超买线
    rsi_oversold: Optional[float] = 30.0          # RSI 超卖线

    # 量能类
    volume_surge_ratio: Optional[float] = 2.0     # 量比 > 2 触发放量
    volume_shrink_ratio: Optional[float] = 0.5    # 量比 < 0.5 触发缩量

    # 综合评分类
    score_strong_buy: Optional[float] = 8.0       # 综合分 ≥ 8 强烈看多
    score_strong_sell: Optional[float] = 2.0      # 综合分 ≤ 2 强烈看空

    # 开关：哪些类别的预警启用
    enable_price: bool = True
    enable_ma: bool = True
    enable_rsi: bool = True
    enable_volume: bool = True
    enable_pattern: bool = True
    enable_mtf: bool = True
    enable_fund_flow: bool = True
    enable_score: bool = True


# =========================================================================
# 2. 主函数：扫描所有预警条件
# =========================================================================
def scan_alerts(
    df: pd.DataFrame,
    config: Optional[AlertConfig] = None,
    context: Optional[Dict[str, Any]] = None,
) -> List[Alert]:
    """扫描所有预警条件，返回触发的预警列表

    Parameters
    ----------
    df : DataFrame
        标的 K 线，需含 date/open/high/low/close/volume/ma5/ma20/rsi。
    config : AlertConfig, optional
        预警阈值配置，默认用 ``AlertConfig()``。
    context : dict, optional
        预计算的分析结果（避免重复计算），可包含：
        - ``patterns``: detect_patterns 的输出
        - ``mtf``: multi_timeframe_analysis 的输出
        - ``fund_flow``: fund_flow_summary 的输出
        - ``score``: composite_score 的输出
        - ``support_resistance``: find_support_resistance 的输出
        若缺省则本函数内部会调用对应模块计算。

    Returns
    -------
    list[Alert]
        触发的预警列表，按级别权重降序排列（紧急在前）。
    """
    if df is None or df.empty or len(df) < 2:
        return []

    cfg = config or AlertConfig()
    ctx = context or {}
    alerts: List[Alert] = []

    # ---- 价格类预警 ----
    if cfg.enable_price:
        alerts.extend(_scan_price(df, cfg))

    # ---- 均线类预警 ----
    if cfg.enable_ma:
        alerts.extend(_scan_ma(df, cfg))

    # ---- RSI 类预警 ----
    if cfg.enable_rsi:
        alerts.extend(_scan_rsi(df, cfg))

    # ---- 量能类预警 ----
    if cfg.enable_volume:
        alerts.extend(_scan_volume(df, cfg))

    # ---- 形态类预警 ----
    if cfg.enable_pattern:
        alerts.extend(_scan_pattern(df, ctx))

    # ---- 多时间框架类预警 ----
    if cfg.enable_mtf:
        alerts.extend(_scan_mtf(df, ctx))

    # ---- 资金流向类预警 ----
    if cfg.enable_fund_flow:
        alerts.extend(_scan_fund_flow(df, ctx))

    # ---- 综合评分类预警 ----
    if cfg.enable_score:
        alerts.extend(_scan_score(df, ctx, cfg))

    # 按级别权重降序排列（紧急在前，提示在后）
    alerts.sort(key=lambda a: LEVEL_META[a.level]["weight"], reverse=True)
    return alerts


# =========================================================================
# 3. 各类预警扫描子函数
# =========================================================================
def _scan_price(df: pd.DataFrame, cfg: AlertConfig) -> List[Alert]:
    """价格类预警：突破阻力/跌破支撑/创新高/创新低/大涨/大跌"""
    alerts: List[Alert] = []
    if len(df) < 2:
        return alerts

    close = df["close"].astype(float)
    latest = float(close.iloc[-1])
    prev = float(close.iloc[-2])
    if prev <= 0:
        return alerts

    # 单日涨跌幅
    change_pct = (latest - prev) / prev

    # 大涨
    if cfg.price_surge_pct is not None and change_pct >= cfg.price_surge_pct:
        alerts.append(Alert(
            type="PRICE_SURGE",
            level=LEVEL_WATCH,
            title=f"单日大涨 {change_pct:+.2%}",
            message=f"最新收盘 {latest:.3f}，较前日 {prev:.3f} 上涨 {change_pct:+.2%}，"
                    f"超过 {cfg.price_surge_pct:.1%} 警戒线。",
            suggestion="关注是否有利好消息支撑；若已持仓可考虑部分止盈，"
                       "若未持仓避免追高，等回调或确认突破后再介入。",
            value=change_pct,
        ))

    # 大跌
    if cfg.price_plunge_pct is not None and change_pct <= cfg.price_plunge_pct:
        alerts.append(Alert(
            type="PRICE_PLUNGE",
            level=LEVEL_URGENT,
            title=f"单日大跌 {change_pct:+.2%}",
            message=f"最新收盘 {latest:.3f}，较前日 {prev:.3f} 下跌 {change_pct:+.2%}，"
                    f"超过 {cfg.price_plunge_pct:.1%} 警戒线。",
            suggestion="检查是否有利空消息；已持仓者评估止损位是否有效，"
                       "未持仓者不要急于抄底，等企稳信号出现再考虑。",
            value=change_pct,
        ))

    # 创 N 日新高
    if cfg.new_high_days is not None and len(close) > cfg.new_high_days:
        window = close.tail(cfg.new_high_days)
        if latest >= float(window.max()):
            alerts.append(Alert(
                type="PRICE_NEW_HIGH",
                level=LEVEL_WATCH,
                title=f"创 {cfg.new_high_days} 日新高",
                message=f"最新收盘 {latest:.3f}，为最近 {cfg.new_high_days} 个交易日最高价。",
                suggestion="新高代表趋势强劲；关注是否放量确认，"
                           "若缩量创新高需警惕背离风险。",
                value=latest,
            ))

    # 创 N 日新低
    if cfg.new_low_days is not None and len(close) > cfg.new_low_days:
        window = close.tail(cfg.new_low_days)
        if latest <= float(window.min()):
            alerts.append(Alert(
                type="PRICE_NEW_LOW",
                level=LEVEL_WARN,
                title=f"创 {cfg.new_low_days} 日新低",
                message=f"最新收盘 {latest:.3f}，为最近 {cfg.new_low_days} 个交易日最低价。",
                suggestion="新低代表趋势疲弱；关注是否有支撑位 nearby，"
                           "若破位下行需警惕加速下跌风险。",
                value=latest,
            ))

    # 突破阻力位 / 跌破支撑位（需要 context 提供支撑阻力）
    # 这部分在 _scan_sr_break 中处理，需要 support_resistance context
    alerts.extend(_scan_sr_break(df, cfg, latest))

    return alerts


def _scan_sr_break(df: pd.DataFrame, cfg: AlertConfig, latest: float) -> List[Alert]:
    """突破阻力位 / 跌破支撑位预警（依赖 support_resistance 模块）"""
    alerts: List[Alert] = []
    if cfg.sr_break_pct is None:
        return alerts

    # 延迟导入，避免循环依赖
    try:
        from analysis.support_resistance import find_support_resistance
    except ImportError:
        return alerts

    try:
        sr = find_support_resistance(df)
    except Exception as e:
        logger.debug(f"支撑阻力位计算失败: {e}")
        return alerts

    resistances = sr.get("resistance", [])
    supports = sr.get("support", [])

    # 突破阻力位：当前价 > 阻力位 * (1 + 阈值)
    for r in resistances:
        if r > 0 and latest > r * (1 + cfg.sr_break_pct):
            alerts.append(Alert(
                type="PRICE_BREAK_RESISTANCE",
                level=LEVEL_WATCH,
                title=f"突破阻力位 {r:.3f}",
                message=f"最新价 {latest:.3f} 突破阻力位 {r:.3f}，"
                        f"超出 {cfg.sr_break_pct:.1%} 确认线。",
                suggestion="突破阻力位是看涨信号；关注回踩是否站稳阻力位上方，"
                           "站稳则阻力变支撑，趋势可能延续。",
                value=r,
            ))
            break  # 只报最近的一个阻力位

    # 跌破支撑位：当前价 < 支撑位 * (1 - 阈值)
    for s in supports:
        if s > 0 and latest < s * (1 - cfg.sr_break_pct):
            alerts.append(Alert(
                type="PRICE_BREAK_SUPPORT",
                level=LEVEL_URGENT,
                title=f"跌破支撑位 {s:.3f}",
                message=f"最新价 {latest:.3f} 跌破支撑位 {s:.3f}，"
                        f"超出 {cfg.sr_break_pct:.1%} 确认线。",
                suggestion="跌破支撑位是看跌信号；支撑变阻力，"
                           "已持仓者需评估是否止损，未持仓者等企稳再考虑。",
                value=s,
            ))
            break  # 只报最近的一个支撑位

    return alerts


def _scan_ma(df: pd.DataFrame, cfg: AlertConfig) -> List[Alert]:
    """均线类预警：金叉 / 死叉 / 站上 MA20 / 跌破 MA20"""
    alerts: List[Alert] = []
    ma_short_col = f"ma{cfg.ma_short}"
    ma_long_col = f"ma{cfg.ma_long}"

    if ma_short_col not in df.columns or ma_long_col not in df.columns:
        return alerts
    if len(df) < 3:
        return alerts

    ma_s = df[ma_short_col].astype(float)
    ma_l = df[ma_long_col].astype(float)

    # 跳过 NaN（均线 warmup 期）
    valid = ma_s.notna() & ma_l.notna()
    if valid.sum() < 2:
        return alerts

    cur_s = float(ma_s.iloc[-1])
    cur_l = float(ma_l.iloc[-1])
    prev_s = float(ma_s.iloc[-2])
    prev_l = float(ma_l.iloc[-2])

    if any(np.isnan([cur_s, cur_l, prev_s, prev_l])):
        return alerts

    close = float(df["close"].iloc[-1])

    # 金叉：昨日短均线在下，今日短均线上穿长均线
    if prev_s <= prev_l and cur_s > cur_l:
        alerts.append(Alert(
            type="MA_GOLDEN_CROSS",
            level=LEVEL_WATCH,
            title=f"MA{cfg.ma_short}/MA{cfg.ma_long} 金叉",
            message=f"短周期均线 MA{cfg.ma_short}（{cur_s:.3f}）向上穿过长周期均线 "
                    f"MA{cfg.ma_long}（{cur_l:.3f}），形成金叉。",
            suggestion="金叉是看涨信号；可关注后续是否放量确认，"
                       "结合其他指标（RSI/资金流）判断介入时机。",
            value=cur_s - cur_l,
        ))

    # 死叉：昨日短均线在上，今日短均线下穿长均线
    if prev_s >= prev_l and cur_s < cur_l:
        alerts.append(Alert(
            type="MA_DEATH_CROSS",
            level=LEVEL_URGENT,
            title=f"MA{cfg.ma_short}/MA{cfg.ma_long} 死叉",
            message=f"短周期均线 MA{cfg.ma_short}（{cur_s:.3f}）向下穿过长周期均线 "
                    f"MA{cfg.ma_long}（{cur_l:.3f}），形成死叉。",
            suggestion="死叉是看跌信号；已持仓者需警惕，考虑减仓或设止损，"
                       "未持仓者等待信号修复再考虑介入。",
            value=cur_s - cur_l,
        ))

    # 站上 MA20（收盘价从下方上穿 MA20）
    if ma_long_col == "ma20" and len(df) >= 2:
        prev_close = float(df["close"].iloc[-2])
        if prev_close <= prev_l and close > cur_l and cur_l > 0:
            alerts.append(Alert(
                type="PRICE_ABOVE_MA20",
                level=LEVEL_WATCH,
                title="收盘价站上 MA20",
                message=f"最新收盘 {close:.3f} 从下方上穿 MA20（{cur_l:.3f}），"
                        f"站上中期均线。",
                suggestion="站上 MA20 是中期趋势转强信号；"
                           "关注 MA20 是否拐头向上，确认趋势反转。",
                value=close - cur_l,
            ))

    # 跌破 MA20（收盘价从上方下穿 MA20）
    if ma_long_col == "ma20" and len(df) >= 2:
        prev_close = float(df["close"].iloc[-2])
        if prev_close >= prev_l and close < cur_l and cur_l > 0:
            alerts.append(Alert(
                type="PRICE_BELOW_MA20",
                level=LEVEL_WARN,
                title="收盘价跌破 MA20",
                message=f"最新收盘 {close:.3f} 从上方下穿 MA20（{cur_l:.3f}），"
                        f"跌破中期均线。",
                suggestion="跌破 MA20 是中期趋势转弱信号；"
                           "已持仓者需警惕，关注 MA20 是否拐头向下。",
                value=close - cur_l,
            ))

    return alerts


def _scan_rsi(df: pd.DataFrame, cfg: AlertConfig) -> List[Alert]:
    """RSI 类预警：超买 / 超卖"""
    alerts: List[Alert] = []
    if "rsi" not in df.columns or len(df) < 2:
        return alerts

    rsi = df["rsi"].astype(float)
    if rsi.isna().all():
        return alerts

    cur_rsi = float(rsi.iloc[-1])
    if np.isnan(cur_rsi):
        return alerts

    # 超买
    if cfg.rsi_overbought is not None and cur_rsi >= cfg.rsi_overbought:
        alerts.append(Alert(
            type="RSI_OVERBOUGHT",
            level=LEVEL_WARN,
            title=f"RSI 超买（{cur_rsi:.1f}）",
            message=f"当前 RSI {cur_rsi:.1f}，超过超买线 {cfg.rsi_overbought:.0f}，"
                    f"短期可能涨过头。",
            suggestion="超买不代表立刻跌，但回调风险升高；"
                       "已持仓者可考虑部分止盈，未持仓者避免追高。",
            value=cur_rsi,
        ))

    # 超卖
    if cfg.rsi_oversold is not None and cur_rsi <= cfg.rsi_oversold:
        alerts.append(Alert(
            type="RSI_OVERSOLD",
            level=LEVEL_WATCH,
            title=f"RSI 超卖（{cur_rsi:.1f}）",
            message=f"当前 RSI {cur_rsi:.1f}，低于超卖线 {cfg.rsi_oversold:.0f}，"
                    f"短期可能跌过头。",
            suggestion="超卖不代表立刻涨，但反弹机会升高；"
                       "可关注是否出现止跌信号（如放量阳线）再考虑介入。",
            value=cur_rsi,
        ))

    return alerts


def _scan_volume(df: pd.DataFrame, cfg: AlertConfig) -> List[Alert]:
    """量能类预警：放量 / 缩量"""
    alerts: List[Alert] = []
    if "volume" not in df.columns or len(df) < 21:
        return alerts

    vol = df["volume"].astype(float)
    if vol.isna().all():
        return alerts

    cur_vol = float(vol.iloc[-1])
    # 过去 20 日平均量（量比基准）
    avg_vol = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.iloc[:-1].mean())
    if avg_vol <= 0 or np.isnan(avg_vol):
        return alerts

    ratio = cur_vol / avg_vol

    # 放量
    if cfg.volume_surge_ratio is not None and ratio >= cfg.volume_surge_ratio:
        alerts.append(Alert(
            type="VOLUME_SURGE",
            level=LEVEL_INFO,
            title=f"放量（量比 {ratio:.2f}）",
            message=f"今日成交量 {cur_vol:,.0f}，为过去 20 日均量 {avg_vol:,.0f} 的 "
                    f"{ratio:.2f} 倍。",
            suggestion="放量配合上涨 → 趋势确认；放量配合下跌 → 抛压沉重；"
                       "放量横盘 → 可能变盘在即。结合价格走势判断。",
            value=ratio,
        ))

    # 缩量
    if cfg.volume_shrink_ratio is not None and ratio <= cfg.volume_shrink_ratio:
        alerts.append(Alert(
            type="VOLUME_SHRINK",
            level=LEVEL_INFO,
            title=f"缩量（量比 {ratio:.2f}）",
            message=f"今日成交量 {cur_vol:,.0f}，仅为过去 20 日均量 {avg_vol:,.0f} 的 "
                    f"{ratio:.2f} 倍。",
            suggestion="缩量上涨 → 上涨动力不足；缩量下跌 → 抛压减轻；"
                       "缩量横盘 → 可能蓄势待发。结合价格走势判断。",
            value=ratio,
        ))

    return alerts


def _scan_pattern(df: pd.DataFrame, ctx: Dict[str, Any]) -> List[Alert]:
    """形态类预警：看涨形态 / 看跌形态"""
    alerts: List[Alert] = []
    # 优先用 context 里预计算的 patterns，避免重复计算
    patterns = ctx.get("patterns")
    if patterns is None:
        try:
            from analysis.patterns import detect_patterns
            patterns = detect_patterns(df)
        except Exception as e:
            logger.debug(f"形态识别失败: {e}")
            return alerts

    if not patterns:
        return alerts

    for p in patterns:
        name = p.get("name", "")
        direction = p.get("direction", "")
        confidence = p.get("confidence", 0)
        emoji_bull = "🟢" if direction in ("看涨", "bull", "bullish") else ""
        emoji_bear = "🔴" if direction in ("看跌", "bear", "bearish") else ""

        if direction in ("看涨", "bull", "bullish"):
            alerts.append(Alert(
                type="PATTERN_BULLISH",
                level=LEVEL_WATCH,
                title=f"看涨形态：{name}",
                message=f"识别到 {name}（{direction}，置信度 {confidence:.0%}）。"
                        f"{p.get('note', '')}",
                suggestion="看涨形态是机会信号；建议结合成交量、均线、"
                           "支撑阻力位综合判断，确认后考虑轻仓试探。",
                value=float(confidence),
            ))
        elif direction in ("看跌", "bear", "bearish"):
            alerts.append(Alert(
                type="PATTERN_BEARISH",
                level=LEVEL_WARN,
                title=f"看跌形态：{name}",
                message=f"识别到 {name}（{direction}，置信度 {confidence:.0%}）。"
                        f"{p.get('note', '')}",
                suggestion="看跌形态是风险信号；已持仓者需警惕，"
                           "考虑减仓或设紧止损，未持仓者继续观望。",
                value=float(confidence),
            ))

    return alerts


def _scan_mtf(df: pd.DataFrame, ctx: Dict[str, Any]) -> List[Alert]:
    """多时间框架类预警：多周期共振"""
    alerts: List[Alert] = []
    mtf = ctx.get("mtf")
    if mtf is None:
        try:
            from analysis.multi_timeframe import multi_timeframe_analysis
            mtf = multi_timeframe_analysis(df)
        except Exception as e:
            logger.debug(f"多时间框架分析失败: {e}")
            return alerts

    alignment = mtf.get("alignment", "")
    bias_score = mtf.get("bias_score", 0)
    rec = mtf.get("recommendation", "")

    # 一致看涨（至少 2 个周期看涨）
    if "看涨" in alignment and bias_score >= 2:
        alerts.append(Alert(
            type="MTF_BULL_ALIGN",
            level=LEVEL_WATCH,
            title=f"多周期共振看涨（{alignment}）",
            message=f"日/周/月趋势对齐：{alignment}（偏多分 {bias_score}）。{rec}",
            suggestion="多周期共振是较强的趋势信号；"
                       "可考虑顺势操作，但注意入场点和止损设置。",
            value=float(bias_score),
        ))

    # 一致看跌（至少 2 个周期看跌）
    if "看跌" in alignment and bias_score <= -2:
        alerts.append(Alert(
            type="MTF_BEAR_ALIGN",
            level=LEVEL_WARN,
            title=f"多周期共振看跌（{alignment}）",
            message=f"日/周/月趋势对齐：{alignment}（偏空分 {bias_score}）。{rec}",
            suggestion="多周期共振看跌是较强的风险信号；"
                       "已持仓者考虑减仓，未持仓者观望为主。",
            value=float(bias_score),
        ))

    return alerts


def _scan_fund_flow(df: pd.DataFrame, ctx: Dict[str, Any]) -> List[Alert]:
    """资金流向类预警：净流入 / 净流出"""
    alerts: List[Alert] = []
    ff = ctx.get("fund_flow")
    if ff is None:
        try:
            from analysis.fund_flow import fund_flow_summary
            ff = fund_flow_summary(df)
        except Exception as e:
            logger.debug(f"资金流向分析失败: {e}")
            return alerts

    flow_bias = ff.get("flow_bias", "")
    flow_score = float(ff.get("flow_score", 5.0))
    cmf = float(ff.get("cmf", 0.0))

    # 净流入（资金分高 + CMF 正）
    if "流入" in flow_bias and flow_score >= 7.0:
        alerts.append(Alert(
            type="FUND_INFLOW",
            level=LEVEL_WATCH,
            title=f"资金净流入（评分 {flow_score:.1f}）",
            message=f"资金流向：{flow_bias}，CMF {cmf:+.3f}，"
                    f"资金流评分 {flow_score:.1f}/10。",
            suggestion="资金净流入代表主力在买入；"
                       "配合价格走势和趋势信号，可考虑跟随。",
            value=flow_score,
        ))

    # 净流出（资金分低 + CMF 负）
    if "流出" in flow_bias and flow_score <= 3.0:
        alerts.append(Alert(
            type="FUND_OUTFLOW",
            level=LEVEL_WARN,
            title=f"资金净流出（评分 {flow_score:.1f}）",
            message=f"资金流向：{flow_bias}，CMF {cmf:+.3f}，"
                    f"资金流评分 {flow_score:.1f}/10。",
            suggestion="资金净流出代表主力在卖出；"
                       "需警惕价格下跌风险，已持仓者考虑减仓。",
            value=flow_score,
        ))

    return alerts


def _scan_score(df: pd.DataFrame, ctx: Dict[str, Any], cfg: AlertConfig) -> List[Alert]:
    """综合评分类预警：强烈看多 / 强烈看空"""
    alerts: List[Alert] = []
    score = ctx.get("score")
    if score is None:
        try:
            from analysis.fund_flow import composite_score
            score = composite_score(df, mtf=ctx.get("mtf"), pattern_result=ctx.get("patterns"))
        except Exception as e:
            logger.debug(f"综合评分失败: {e}")
            return alerts

    total = float(score.get("total", 5.0))
    level = score.get("level", "")

    # 强烈看多
    if cfg.score_strong_buy is not None and total >= cfg.score_strong_buy:
        alerts.append(Alert(
            type="SCORE_STRONG_BUY",
            level=LEVEL_WATCH,
            title=f"综合评分强烈看多（{total:.1f}/10）",
            message=f"多因子综合评分 {total:.1f}/10，级别「{level}」。"
                    f"趋势/动量/资金流/形态四维度综合判断为强烈看多。",
            suggestion="综合评分高代表多维度信号一致看多；"
                       "可考虑逢低做多，但仍需设置止损，控制仓位。",
            value=total,
        ))

    # 强烈看空
    if cfg.score_strong_sell is not None and total <= cfg.score_strong_sell:
        alerts.append(Alert(
            type="SCORE_STRONG_SELL",
            level=LEVEL_URGENT,
            title=f"综合评分强烈看空（{total:.1f}/10）",
            message=f"多因子综合评分 {total:.1f}/10，级别「{level}」。"
                    f"趋势/动量/资金流/形态四维度综合判断为强烈看空。",
            suggestion="综合评分低代表多维度信号一致看空；"
                       "已持仓者建议减仓或清仓，未持仓者继续观望。",
            value=total,
        ))

    return alerts


# =========================================================================
# 4. 汇总统计
# =========================================================================
def summarize_alerts(alerts: List[Alert]) -> Dict[str, Any]:
    """把预警列表汇总成统计 dict

    Returns
    -------
    dict
        - total: 预警总数
        - by_level: {级别: 数量}
        - by_type: {类型: 数量}
        - has_urgent: 是否有紧急预警
        - has_buy_signal: 是否有买入信号（看涨形态/金叉/超卖/突破阻力/多周期看涨/资金流入/强烈看多）
        - has_sell_signal: 是否有卖出信号（看跌形态/死叉/超买/跌破支撑/多周期看跌/资金流出/强烈看空）
        - headline: 一句话摘要
    """
    by_level: Dict[str, int] = {lv: 0 for lv in LEVEL_META}
    by_type: Dict[str, int] = {}
    for a in alerts:
        by_level[a.level] = by_level.get(a.level, 0) + 1
        by_type[a.type] = by_type.get(a.type, 0) + 1

    # 买入信号类型集合
    buy_types = {
        "MA_GOLDEN_CROSS", "PRICE_BREAK_RESISTANCE", "PATTERN_BULLISH",
        "RSI_OVERSOLD", "MTF_BULL_ALIGN", "FUND_INFLOW", "SCORE_STRONG_BUY",
        "PRICE_NEW_HIGH", "PRICE_ABOVE_MA20", "PRICE_SURGE",
    }
    # 卖出信号类型集合
    sell_types = {
        "MA_DEATH_CROSS", "PRICE_BREAK_SUPPORT", "PATTERN_BEARISH",
        "RSI_OVERBOUGHT", "MTF_BEAR_ALIGN", "FUND_OUTFLOW", "SCORE_STRONG_SELL",
        "PRICE_NEW_LOW", "PRICE_BELOW_MA20", "PRICE_PLUNGE",
    }

    has_buy = any(a.type in buy_types for a in alerts)
    has_sell = any(a.type in sell_types for a in alerts)
    has_urgent = by_level.get(LEVEL_URGENT, 0) > 0

    # 一句话摘要
    parts = []
    if has_urgent:
        parts.append(f"🔴 {by_level[LEVEL_URGENT]} 条紧急")
    if by_level.get(LEVEL_WARN, 0) > 0:
        parts.append(f"🟡 {by_level[LEVEL_WARN]} 条警告")
    if by_level.get(LEVEL_WATCH, 0) > 0:
        parts.append(f"🟢 {by_level[LEVEL_WATCH]} 条关注")
    if by_level.get(LEVEL_INFO, 0) > 0:
        parts.append(f"🔵 {by_level[LEVEL_INFO]} 条提示")

    if not alerts:
        headline = "暂无预警，市场平稳"
    elif has_buy and not has_sell:
        headline = f"信号偏多（{len(alerts)} 条预警），可关注机会"
    elif has_sell and not has_buy:
        headline = f"信号偏空（{len(alerts)} 条预警），需警惕风险"
    elif has_buy and has_sell:
        headline = f"信号分歧（{len(alerts)} 条预警），多空交织，建议观望"
    else:
        headline = f"信息性预警 {len(alerts)} 条"

    return {
        "total": len(alerts),
        "by_level": by_level,
        "by_type": by_type,
        "has_urgent": has_urgent,
        "has_buy_signal": has_buy,
        "has_sell_signal": has_sell,
        "headline": headline,
        "parts": parts,
    }


# =========================================================================
# 5. 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("alerts_test")

    np.random.seed(42)
    n = 300
    dates = pd.date_range("2024-01-01", periods=n)

    # 构造一组带金叉、超买、放量的数据
    close = np.cumprod(1 + np.random.randn(n) * 0.015 + 0.0005) * 10
    # 人为制造最后一天大涨
    close[-1] = close[-2] * 1.05
    # 人为制造放量
    volume = np.random.randint(100000, 500000, n).astype(float)
    volume[-1] = volume[-21:-1].mean() * 3  # 量比 3 倍

    df = pd.DataFrame({
        "date": dates,
        "open": close * 0.99,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
        "volume": volume,
        "amount": volume * close,
        "ma5": pd.Series(close).rolling(5, min_periods=1).mean(),
        "ma20": pd.Series(close).rolling(20, min_periods=1).mean(),
        "rsi": np.linspace(30, 85, n),  # 最后 RSI=85 超买
    })

    log.info("=== 智能盯盘 · 条件预警 冒烟测试 ===")
    alerts = scan_alerts(df)
    summary = summarize_alerts(alerts)

    log.info(f"预警总数: {summary['total']}")
    log.info(f"按级别: {summary['by_level']}")
    log.info(f"按类型: {summary['by_type']}")
    log.info(f"摘要: {summary['headline']}")

    for a in alerts:
        log.info(f"  {LEVEL_META[a.level]['emoji']} [{a.level}] {a.title} — {a.message[:60]}...")

    assert summary["total"] > 0, "应至少触发一条预警"
    assert summary["has_buy_signal"] or summary["has_sell_signal"], "应有买卖信号"
    log.info("✅ 冒烟测试通过")
