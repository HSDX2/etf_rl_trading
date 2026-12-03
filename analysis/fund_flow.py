"""资金流向 + 信号评分模块

参考 KairoTrend 的资金流与情绪评分思路，把价格、量能、形态、多周期趋势
综合成一个 0-10 的"情绪温度计"，并把各项分量的贡献拆出来给用户看。

设计要点
--------
1. **资金流向**：OBV（能量潮）+ CMF（钱德动量）+ A/D（吸筹派发）三个
   经典量价指标，给出方向（流入/流出/中性）和强度。
2. **多因子综合评分**：把趋势、量能、形态、动量四个维度按权重归一到 0-10，
   每个子维度也归一到 0-10 后再加权，方便用户看到"哪里扣分、哪里加分"。
3. **可解释**：每个分量都附文字解释（如"OBV 上行、量价配合良好 +1.2"），
   避免黑盒评分。

返回结构
--------
- ``compute_obv(df)``               : OBV 序列
- ``compute_cmf(df, n)``            : CMF 序列
- ``compute_ad(df)``                : A/D 序列
- ``fund_flow_summary(df)``         : 三指标综合摘要 dict
- ``composite_score(df, mtf, patterns)`` : 0-10 综合评分 dict
- ``format_score_card(score_dict)`` : 评分仪表盘 HTML 片段
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 资金流向三大指标
# =========================================================================
def compute_obv(df: pd.DataFrame) -> pd.Series:
    """OBV（On Balance Volume）能量潮

    收盘上涨 → 当日成交量累加；收盘下跌 → 累减；平 → 不变。
    趋势：OBV 与价格同向上行 = 量价配合；OBV 背离 = 警示。
    """
    if df is None or df.empty or "close" not in df.columns or "volume" not in df.columns:
        return pd.Series(dtype=float)

    close = df["close"].astype(float).reset_index(drop=True)
    vol = df["volume"].astype(float).reset_index(drop=True)
    sign = np.sign(close.diff().fillna(0.0))  # 涨 +1，跌 -1，平 0
    obv = (sign * vol).cumsum()
    return pd.Series(obv.values, index=df.index)


def compute_cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """CMF（Chaikin Money Flow）钱德动量

    MFM = ((close-low) - (high-close)) / (high-low)
    CMF = sum(MFM * volume, n) / sum(volume, n)
    范围 [-1, 1]，>0 资金净流入，<0 资金净流出。
    """
    if df is None or df.empty or len(df) < 2:
        return pd.Series(dtype=float)

    required = {"high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        return pd.Series(dtype=float)

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    hl_range = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_range
    mfm = mfm.fillna(0.0)
    mfv = mfm * vol

    cmf = mfv.rolling(window=n, min_periods=1).sum() / vol.rolling(window=n, min_periods=1).sum()
    return cmf.fillna(0.0)


def compute_ad(df: pd.DataFrame) -> pd.Series:
    """A/D（Accumulation/Distribution Line）吸筹派发

    CLV = ((close-low) - (high-close)) / (high-low)
    A/D = cumsum(CLV * volume)
    与 OBV 类似但用 close 在区间内位置加权，对小阴小阳更敏感。
    """
    if df is None or df.empty or len(df) < 2:
        return pd.Series(dtype=float)

    required = {"high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        return pd.Series(dtype=float)

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    hl_range = (high - low).replace(0, np.nan)
    clv = ((close - low) - (high - close)) / hl_range
    clv = clv.fillna(0.0)
    ad = (clv * vol).cumsum()
    return ad


# =========================================================================
# 2. 资金流向摘要
# =========================================================================
def fund_flow_summary(df: pd.DataFrame, lookback: int = 20) -> Dict[str, Any]:
    """资金流向综合摘要

    Parameters
    ----------
    df : DataFrame
        需含 high/low/close/volume。
    lookback : int
        用于评估近期资金方向的回看窗口（默认 20 日）。

    Returns
    -------
    dict
        - obv, obv_slope, obv_trend:   OBV 数值 / 斜率 / 方向
        - cmf, cmf_state:             CMF 数值 / 状态标签
        - ad, ad_slope, ad_trend:     A/D 数值 / 斜率 / 方向
        - flow_bias:                  "净流入" / "净流出" / "中性"
        - flow_score:                 0-10 资金流分项分
        - detail:                     各分项文字说明（list[str]）
    """
    if df is None or df.empty or len(df) < 5:
        return {
            "obv": 0.0, "obv_slope": 0.0, "obv_trend": "数据不足",
            "cmf": 0.0, "cmf_state": "数据不足",
            "ad": 0.0, "ad_slope": 0.0, "ad_trend": "数据不足",
            "flow_bias": "数据不足", "flow_score": 5.0, "detail": [],
        }

    obv = compute_obv(df)
    cmf = compute_cmf(df, n=20)
    ad = compute_ad(df)

    n = min(lookback, len(df))
    obv_tail = obv.tail(n)
    ad_tail = ad.tail(n)

    # OBV 趋势：用首末差 / 平均绝对值，归一到 [-1, 1]
    if len(obv_tail) >= 2 and obv_tail.abs().mean() > 0:
        obv_slope = float((obv_tail.iloc[-1] - obv_tail.iloc[0]) / obv_tail.abs().mean())
        obv_slope = max(min(obv_slope, 1.0), -1.0)
    else:
        obv_slope = 0.0

    # A/D 趋势：同上
    if len(ad_tail) >= 2 and ad_tail.abs().mean() > 0:
        ad_slope = float((ad_tail.iloc[-1] - ad_tail.iloc[0]) / ad_tail.abs().mean())
        ad_slope = max(min(ad_slope, 1.0), -1.0)
    else:
        ad_slope = 0.0

    cmf_now = float(cmf.iloc[-1])
    if cmf_now > 0.05:
        cmf_state = "资金净流入"
    elif cmf_now < -0.05:
        cmf_state = "资金净流出"
    else:
        cmf_state = "资金中性"

    # 整体资金倾向：三指标综合
    bull_votes = sum([
        obv_slope > 0.05,
        cmf_now > 0.05,
        ad_slope > 0.05,
    ])
    bear_votes = sum([
        obv_slope < -0.05,
        cmf_now < -0.05,
        ad_slope < -0.05,
    ])

    if bull_votes >= 2:
        flow_bias = "净流入"
    elif bear_votes >= 2:
        flow_bias = "净流出"
    else:
        flow_bias = "中性"

    if obv_slope > 0.05:
        obv_trend = "上行"
    elif obv_slope < -0.05:
        obv_trend = "下行"
    else:
        obv_trend = "走平"

    if ad_slope > 0.05:
        ad_trend = "上行"
    elif ad_slope < -0.05:
        ad_trend = "下行"
    else:
        ad_trend = "走平"

    # 量价配合度（额外加分项）：价格上涨 + OBV 上行 = 量价齐升
    price_ret = 0.0
    if len(df) >= 5:
        price_ret = float(df["close"].iloc[-1] / df["close"].iloc[-min(5, len(df))] - 1.0)
    price_up = price_ret > 0
    obv_up = obv_slope > 0.05
    volume_price_synergy = price_up and obv_up

    # 资金流分项 0-10 分：以 cmf_now 为主，obv/ad_slope 调整
    base = 5.0 + cmf_now * 10.0  # CMF=0.2 → +2 分
    base += obv_slope * 1.5      # OBV 斜率 ±1 → ±1.5
    base += ad_slope * 1.0       # A/D 斜率 ±1 → ±1
    if volume_price_synergy:
        base += 0.8  # 量价齐升额外奖
    flow_score = float(max(0.0, min(10.0, base)))

    detail = [
        f"OBV 趋势：{obv_trend}（近 {n} 日标准化斜率 {obv_slope:+.2f}）",
        f"CMF(20)：{cmf_now:+.3f}，{cmf_state}",
        f"A/D 趋势：{ad_trend}（近 {n} 日标准化斜率 {ad_slope:+.2f}）",
    ]
    if volume_price_synergy:
        detail.append("✅ 量价齐升：价格上涨 + 成交量配合，强势信号")
    elif (not price_up) and obv_up:
        detail.append("⚠️ 量价背离：价跌量增，可能存在底部吸筹")
    elif price_up and (not obv_up):
        detail.append("⚠️ 量价背离：价升量缩，上涨动能不足")

    return {
        "obv": float(obv.iloc[-1]),
        "obv_slope": obv_slope,
        "obv_trend": obv_trend,
        "cmf": cmf_now,
        "cmf_state": cmf_state,
        "ad": float(ad.iloc[-1]),
        "ad_slope": ad_slope,
        "ad_trend": ad_trend,
        "flow_bias": flow_bias,
        "flow_score": flow_score,
        "detail": detail,
        "volume_price_synergy": volume_price_synergy,
    }


# =========================================================================
# 3. 各子维度 0-10 分（可解释）
# =========================================================================
def _score_trend(df: pd.DataFrame, mtf: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """趋势维度 0-10：结合多周期共振 + 价格相对 MA20"""
    score = 5.0
    reasons: List[str] = []

    # 优先用多周期共振结论
    if mtf is not None:
        align = mtf.get("alignment", "")
        bias = mtf.get("bias_score", 0)
        if "看涨" in align:
            score += 2.0
            reasons.append(f"多周期{align}（bias={bias:+d}）+2.0")
        elif "看跌" in align:
            score -= 2.0
            reasons.append(f"多周期{align}（bias={bias:+d}）-2.0")
        else:
            reasons.append(f"多周期{align}（bias={bias:+d}）+0")
    else:
        reasons.append("无多周期数据 +0")

    # 价格相对 MA20
    if df is not None and not df.empty and "ma20" in df.columns:
        close = float(df["close"].iloc[-1])
        ma20 = float(df["ma20"].iloc[-1])
        if ma20 > 0:
            dev = (close - ma20) / ma20
            score += float(np.clip(dev * 30, -1.5, 1.5))
            reasons.append(f"价格/MA20 偏离 {dev:+.2%} {dev*30:+.2f}")

    score = float(max(0.0, min(10.0, score)))
    return {"score": score, "reasons": reasons}


def _score_momentum(df: pd.DataFrame) -> Dict[str, Any]:
    """动量维度 0-10：基于 RSI + 近 5 日 / 20 日涨跌"""
    score = 5.0
    reasons: List[str] = []

    if df is None or df.empty or len(df) < 5:
        return {"score": 5.0, "reasons": ["数据不足 +0"]}

    rsi = float(df["rsi"].iloc[-1]) if "rsi" in df.columns else 50.0
    # RSI 50 为中性；>70 超买反向扣分（过热）；<30 超卖反向加分（反弹机会）
    if rsi > 70:
        score -= 1.5
        reasons.append(f"RSI {rsi:.0f} 超买 -1.5")
    elif rsi < 30:
        score += 1.0
        reasons.append(f"RSI {rsi:.0f} 超卖 +1.0（潜在反弹）")
    elif rsi > 55:
        score += 0.8
        reasons.append(f"RSI {rsi:.0f} 偏强 +0.8")
    elif rsi < 45:
        score -= 0.8
        reasons.append(f"RSI {rsi:.0f} 偏弱 -0.8")
    else:
        reasons.append(f"RSI {rsi:.0f} 中性 +0")

    # 近 5 日 / 20 日涨跌
    close = df["close"].astype(float)
    if len(close) >= 6:
        ret5 = float(close.iloc[-1] / close.iloc[-6] - 1.0)
        score += float(np.clip(ret5 * 50, -1.5, 1.5))
        reasons.append(f"5 日涨跌 {ret5:+.2%} {ret5*50:+.2f}")
    if len(close) >= 21:
        ret20 = float(close.iloc[-1] / close.iloc[-21] - 1.0)
        score += float(np.clip(ret20 * 20, -1.5, 1.5))
        reasons.append(f"20 日涨跌 {ret20:+.2%} {ret20*20:+.2f}")

    score = float(max(0.0, min(10.0, score)))
    return {"score": score, "reasons": reasons}


def _score_flow(df: pd.DataFrame) -> Dict[str, Any]:
    """量能维度 0-10：直接复用 fund_flow_summary 的 flow_score"""
    ff = fund_flow_summary(df)
    score = ff["flow_score"]
    reasons = list(ff["detail"])
    return {"score": score, "reasons": reasons, "flow": ff}


def _score_pattern(df: pd.DataFrame, pattern_result: Optional[Any] = None) -> Dict[str, Any]:
    """形态维度 0-10：基于已识别的形态给加减分
    无形态数据时给中性 5 分。

    pattern_result 兼容两种传入：
    - list[dict]  : detect_patterns() 的直接输出
    - dict        : 含 "patterns" 键的 dict（兼容旧调用）
    """
    score = 5.0
    reasons: List[str] = []

    # 归一为 list
    if pattern_result is None:
        patterns_list = []
    elif isinstance(pattern_result, list):
        patterns_list = pattern_result
    elif isinstance(pattern_result, dict) and "patterns" in pattern_result:
        patterns_list = pattern_result["patterns"] or []
    else:
        patterns_list = []

    if not patterns_list:
        return {"score": 5.0, "reasons": ["未识别到关键形态 +0"], "patterns": []}

    # 形态信号分：看涨形态 +1.5，看跌 -1.5
    bull_types = {"头肩底", "双底", "看涨三角形", "上升楔形", "看涨旗形"}
    bear_types = {"头肩顶", "双顶", "看跌三角形", "下降楔形", "看跌旗形"}
    bull_n = 0
    bear_n = 0
    types_found: List[str] = []
    for p in patterns_list:
        # 兼容 "type" / "name" 两种键名
        t = p.get("type", "") if isinstance(p, dict) else ""
        if not t:
            t = p.get("name", "") if isinstance(p, dict) else ""
        types_found.append(t)
        if t in bull_types:
            bull_n += 1
        elif t in bear_types:
            bear_n += 1

    delta = (bull_n - bear_n) * 1.5
    score += delta
    if delta != 0:
        reasons.append(f"形态信号：{','.join(types_found[:3])} {delta:+.1f}")
    else:
        reasons.append(f"识别到形态：{','.join(types_found[:3])} +0")

    score = float(max(0.0, min(10.0, score)))
    return {"score": score, "reasons": reasons, "patterns": types_found}


# =========================================================================
# 4. 多因子综合评分
# =========================================================================
# 权重：可调
WEIGHTS = {
    "trend": 0.30,      # 多周期趋势
    "momentum": 0.20,   # 动量（RSI + 涨跌幅）
    "flow": 0.35,       # 资金流向（最大权重）
    "pattern": 0.15,    # 形态识别
}


def composite_score(
    df: pd.DataFrame,
    mtf: Optional[Dict[str, Any]] = None,
    pattern_result: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """多因子综合评分 0-10

    Parameters
    ----------
    df : DataFrame
        需含 close/rsi/ma20 等。
    mtf : dict, optional
        multi_timeframe_analysis 的输出。
    pattern_result : dict, optional
        detect_chart_patterns 的输出。
    weights : dict, optional
        自定义权重（默认 WEIGHTS）。

    Returns
    -------
    dict
        - total: 0-10 综合分
        - level: 强烈看多/看多/中性/看空/强烈看空
        - components: {trend/momentum/flow/pattern: dict(score, reasons)}
        - weights: 实际使用的权重
    """
    w = weights or WEIGHTS
    s_trend = _score_trend(df, mtf)
    s_momo = _score_momentum(df)
    s_flow = _score_flow(df)
    s_pat = _score_pattern(df, pattern_result)

    total = (
        s_trend["score"] * w["trend"]
        + s_momo["score"] * w["momentum"]
        + s_flow["score"] * w["flow"]
        + s_pat["score"] * w["pattern"]
    )
    total = float(max(0.0, min(10.0, total)))

    if total >= 8.0:
        level = "强烈看多"
        emoji = "🟢🟢"
    elif total >= 6.5:
        level = "看多"
        emoji = "🟢"
    elif total >= 4.5:
        level = "中性"
        emoji = "⚪"
    elif total >= 3.0:
        level = "看空"
        emoji = "🔴"
    else:
        level = "强烈看空"
        emoji = "🔴🔴"

    return {
        "total": total,
        "level": level,
        "emoji": emoji,
        "components": {
            "trend": s_trend,
            "momentum": s_momo,
            "flow": s_flow,
            "pattern": s_pat,
        },
        "weights": w,
    }


# =========================================================================
# 5. 文字摘要
# =========================================================================
def ff_summary(ff: Dict[str, Any]) -> str:
    """资金流向文字摘要（供 dashboard 或日志）"""
    bias_emoji = {"净流入": "🟢", "净流出": "🔴", "中性": "⚪"}.get(ff["flow_bias"], "⚪")
    return (
        f"{bias_emoji} **{ff['flow_bias']}**（资金流分项 {ff['flow_score']:.1f}/10）\n\n"
        f"- OBV 趋势：{ff['obv_trend']}（斜率 {ff['obv_slope']:+.2f}）\n"
        f"- CMF(20)：{ff['cmf']:+.3f}，{ff['cmf_state']}\n"
        f"- A/D 趋势：{ff['ad_trend']}（斜率 {ff['ad_slope']:+.2f}）\n"
    )


def score_summary(score: Dict[str, Any]) -> str:
    """综合评分文字摘要"""
    s = score
    lines = [
        f"{s['emoji']} **{s['level']}** —— {s['total']:.1f} / 10",
        "",
        "| 维度 | 权重 | 分数 | 关键依据 |",
        "|---|---|---|---|",
    ]
    label_map = {
        "trend": "多周期趋势",
        "momentum": "动量(RSI/涨跌)",
        "flow": "资金流向",
        "pattern": "形态识别",
    }
    for key in ("trend", "momentum", "flow", "pattern"):
        comp = s["components"][key]
        w = s["weights"][key]
        reason = comp["reasons"][0] if comp["reasons"] else "—"
        lines.append(
            f"| {label_map[key]} | {w:.0%} | **{comp['score']:.1f}** | {reason} |"
        )
    return "\n".join(lines)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("ff_test")

    # 构造带趋势的合成数据
    np.random.seed(42)
    n = 500
    close = np.cumprod(1 + np.random.randn(n) * 0.01 + 0.001) * 10
    high = close * (1 + np.abs(np.random.randn(n)) * 0.005)
    low = close * (1 - np.abs(np.random.randn(n)) * 0.005)
    volume = np.random.randint(1e6, 1e7, n).astype(float)
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close, "high": high, "low": low,
        "close": close, "volume": volume,
    })
    # 加一些技术指标（与 dashboard 实际一致），复用统一指标库
    from analysis.factors.indicators import add_indicators
    df = add_indicators(df, ma_windows=(5, 20), rsi_period=14)

    log.info(f"合成数据: {len(df)} 条")

    # 资金流
    ff = fund_flow_summary(df)
    log.info("\n" + ff_summary(ff))

    # 综合评分（无 mtf/pattern）
    score = composite_score(df, mtf=None, pattern_result=None)
    log.info("\n" + score_summary(score))
    log.info(f"总分: {score['total']:.2f}, 等级: {score['level']}")
    log.info("=== fund_flow.py 冒烟测试通过 ===")
