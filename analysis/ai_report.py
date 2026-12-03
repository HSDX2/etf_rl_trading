"""AI 结构化分析报告模块

参考 KairoTrend 的 "AI Structured Read"，把前面所有分析模块的输出
（形态识别、多时间框架、资金流向、综合评分、支撑/阻力、风险计划）汇总成
一段自然语言的操作建议，让普通用户也能秒懂"现在该怎么操作"。

设计要点
--------
1. **纯规则驱动**：不调用 LLM，用模板 + 规则拼接，毫秒级响应、零成本。
2. **可解释**：报告每句话都对应一个模块的输出，不编造。
3. **分段输出**：市场概况 → 趋势 → 资金 → 形态 → 风险 → 操作建议，
   结构清晰，类似研报摘要。

返回结构
--------
- ``generate_report(df, mtf, ff, score, sr, risk, patterns)`` : dict
- ``format_report(report)`` : 文字摘要
"""
from typing import Any, Dict, List, Optional

import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 结构化报告生成
# =========================================================================
def generate_report(
    df: pd.DataFrame,
    code: str = "",
    name: str = "",
    mtf: Optional[Dict[str, Any]] = None,
    ff: Optional[Dict[str, Any]] = None,
    score: Optional[Dict[str, Any]] = None,
    sr: Optional[Dict[str, Any]] = None,
    risk: Optional[Dict[str, Any]] = None,
    patterns: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """生成 AI 结构化分析报告

    Parameters
    ----------
    df : DataFrame
        原始 K 线数据。
    code, name : str
        ETF 代码和名称。
    mtf : dict
        multi_timeframe_analysis 的输出。
    ff : dict
        fund_flow_summary 的输出。
    score : dict
        composite_score 的输出。
    sr : dict
        find_support_resistance 的输出。
    risk : dict
        risk_plan 的输出。
    patterns : list[dict]
        detect_patterns 的输出。

    Returns
    -------
    dict
        - title: 报告标题
        - sections: list[dict]，每段 {heading, content}
        - action: 操作建议（做多/观望/减仓 等）
        - confidence: 信心度 0-1
        - summary: 一句话总结
    """
    if df is None or df.empty:
        return _empty_report()

    latest = df.iloc[-1]
    close = float(latest["close"])

    # 近期涨跌
    ret_5d = 0.0
    if len(df) >= 6:
        ret_5d = close / float(df["close"].iloc[-6]) - 1.0

    sections: List[Dict[str, str]] = []

    # ---- 1. 市场概况 ----
    ticker = f"{code} {name}".strip()
    trend_word = "上涨" if ret_5d > 0 else "下跌"
    overview = (
        f"{ticker}最新收盘 **{close:.4f}**，近 5 日{trend_word} "
        f"**{ret_5d:+.2%}**。"
    )
    sections.append({"heading": "📊 市场概况", "content": overview})

    # ---- 2. 多周期趋势 ----
    if mtf:
        align = mtf.get("alignment", "—")
        bias = mtf.get("bias_score", 0)
        d = mtf.get("daily", {})
        w = mtf.get("weekly", {})
        m = mtf.get("monthly", {})
        trend_text = (
            f"多周期共振状态：**{align}**（bias = {bias:+d}）。"
            f"日线 {d.get('direction', '—')}、周线 {w.get('direction', '—')}、"
            f"月线 {m.get('direction', '—')}。"
        )
        if "看涨" in align:
            trend_text += "趋势偏多，但需关注短期回调风险。"
        elif "看跌" in align:
            trend_text += "趋势偏空，建议耐心等待企稳信号。"
        elif "分歧" in align:
            trend_text += "周期之间方向不一致，短期可能震荡，方向不明确。"
        else:
            trend_text += "各周期均显示震荡，缺乏明确趋势。"
        sections.append({"heading": "🔄 趋势分析", "content": trend_text})

    # ---- 3. 资金流向 ----
    if ff:
        bias = ff.get("flow_bias", "—")
        ff_score = ff.get("flow_score", 5.0)
        obv_t = ff.get("obv_trend", "—")
        cmf = ff.get("cmf", 0.0)
        ad_t = ff.get("ad_trend", "—")
        flow_text = (
            f"资金流向：**{bias}**（资金流分项 {ff_score:.1f}/10）。"
            f"OBV {obv_t}，CMF(20) {cmf:+.3f}，A/D {ad_t}。"
        )
        if ff.get("volume_price_synergy"):
            flow_text += " ✅ 量价齐升，资金配合良好。"
        elif bias == "净流出":
            flow_text += " 资金在撤退，注意下行风险。"
        elif bias == "中性":
            flow_text += " 资金态度不明确，建议观望。"
        sections.append({"heading": "💰 资金分析", "content": flow_text})

    # ---- 4. 形态识别 ----
    if patterns is not None:
        if patterns:
            pat_names = [p.get("name", p.get("type", "?")) for p in patterns[:3]]
            dirs = [p.get("direction", "") for p in patterns[:3]]
            pat_text = f"近期识别到 **{len(patterns)} 个形态**：" + "、".join(pat_names) + "。"
            if "看涨" in dirs:
                pat_text += " 其中包含看涨形态，可能存在反弹机会。"
            elif "看跌" in dirs:
                pat_text += " 其中包含看跌形态，警惕回调风险。"
        else:
            pat_text = "近期未识别到明显的图表形态，结构信号偏中性。"
        sections.append({"heading": "🔍 形态分析", "content": pat_text})

    # ---- 5. 支撑/阻力 ----
    if sr and sr.get("levels"):
        cp = sr["current_price"]
        nr = sr.get("nearest_resistance")
        ns = sr.get("nearest_support")
        sr_text = f"当前价 {cp:.4f}。"
        if nr:
            r_dist = (nr - cp) / cp * 100
            sr_text += f" 上方最近阻力 **{nr:.4f}**（+{r_dist:.1f}%），"
        if ns:
            s_dist = (cp - ns) / cp * 100
            sr_text += f" 下方最近支撑 **{ns:.4f}**（-{s_dist:.1f}%）。"
        if nr and ns:
            sr_text += " 当前处于支撑与阻力之间，关注突破方向。"
        sections.append({"heading": "📐 关键价位", "content": sr_text})

    # ---- 6. 风险计划 ----
    if risk and risk.get("entry", 0) > 0:
        risk_text = (
            f"基于 ATR({risk.get('atr_period', 14)}) = {risk['atr']:.4f}，"
            f"建议止损 **{risk['stop_loss']:.4f}**，"
            f"止盈目标 "
            + " / ".join([f"{tp['rr']:.0f}R={tp['price']:.4f}" for tp in risk.get("take_profits", [])])
            + f"。仓位建议 **{risk['shares']} 股**（{risk['position_pct']:.1%}），"
            f"最大亏损 {risk['max_loss']:.0f} 元。"
        )
        sections.append({"heading": "🛡️ 风险管理", "content": risk_text})

    # ---- 7. 综合评分 + 操作建议 ----
    action = "观望"
    confidence = 0.5
    if score:
        total = score.get("total", 5.0)
        level = score.get("level", "中性")
        emoji = score.get("emoji", "⚪")

        if total >= 8.0:
            action = "逢低做多"
            confidence = 0.85
        elif total >= 6.5:
            action = "轻仓做多"
            confidence = 0.70
        elif total >= 4.5:
            action = "观望"
            confidence = 0.50
        elif total >= 3.0:
            action = "减仓观望"
            confidence = 0.65
        else:
            action = "清仓避险"
            confidence = 0.80

        score_text = (
            f"{emoji} 综合评分 **{total:.1f}/10**（{level}）。"
            f"趋势 {score['components']['trend']['score']:.1f}、"
            f"动量 {score['components']['momentum']['score']:.1f}、"
            f"资金 {score['components']['flow']['score']:.1f}、"
            f"形态 {score['components']['pattern']['score']:.1f}。"
        )
        sections.append({"heading": "📋 综合评分", "content": score_text})

    # ---- 一句话总结 ----
    summary_parts = []
    if mtf:
        summary_parts.append(mtf.get("alignment", ""))
    if ff:
        summary_parts.append(ff.get("flow_bias", ""))
    if score:
        summary_parts.append(score.get("level", ""))
    summary = f"操作建议：**{action}**（信心度 {confidence:.0%}）。" + " · ".join(summary_parts)

    title = f"📊 {ticker} AI 结构化分析报告" if ticker else "📊 AI 结构化分析报告"

    return {
        "title": title,
        "sections": sections,
        "action": action,
        "confidence": confidence,
        "summary": summary,
    }


def _empty_report() -> Dict[str, Any]:
    return {
        "title": "📊 AI 结构化分析报告",
        "sections": [{"heading": "⚠️", "content": "数据不足，无法生成报告"}],
        "action": "观望",
        "confidence": 0.0,
        "summary": "数据不足",
    }


# =========================================================================
# 2. 文字格式化
# =========================================================================
def format_report(report: Dict[str, Any]) -> str:
    """格式化报告为 markdown 文字"""
    if not report:
        return "⚠️ 无法生成报告"

    lines = [f"## {report['title']}", ""]
    for sec in report.get("sections", []):
        lines.append(f"### {sec['heading']}")
        lines.append(sec["content"])
        lines.append("")

    lines.append("---")
    lines.append(f"**{report['summary']}**")
    return "\n".join(lines)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("report_test")

    import numpy as np
    from analysis.multi_timeframe import multi_timeframe_analysis
    from analysis.fund_flow import fund_flow_summary, composite_score
    from analysis.support_resistance import find_support_resistance
    from analysis.risk_manager import risk_plan
    from analysis.patterns import detect_patterns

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
    from analysis.factors.indicators import add_indicators
    df = add_indicators(df, ma_windows=(5, 20), rsi_period=14)

    mtf = multi_timeframe_analysis(df)
    ff = fund_flow_summary(df)
    patterns = detect_patterns(df, window=3, lookback=60)
    score = composite_score(df, mtf=mtf, pattern_result=patterns)
    sr = find_support_resistance(df, lookback=120)
    risk = risk_plan(df, account_size=100_000, risk_pct=0.01,
                     support=sr.get("nearest_support"),
                     resistance=sr.get("nearest_resistance"))

    report = generate_report(
        df, code="510300", name="沪深300ETF",
        mtf=mtf, ff=ff, score=score, sr=sr, risk=risk, patterns=patterns,
    )
    log.info("\n" + format_report(report))
    log.info("=== ai_report.py 冒烟测试通过 ===")
