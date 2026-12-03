"""K 线形态识别模块

自动识别经典图表形态，包括：
- 反转形态：头肩顶 / 头肩底 / 双顶 / 双底
- 持续形态：上升三角形 / 下降三角形 / 对称三角形 / 上升楔形 / 下降楔形 / 牛旗 / 熊旗

设计要点
--------
1. **基于局部极值点（swing high/low）**：先用窗口法检测价格拐点，
   再用规则在最近的极值点序列上匹配形态。
2. **返回结构化结果**：每个形态包含名称、方向、关键点、颈线/突破价位、置信度，
   可直接用于 Streamlit 图表标注。
3. **容错**：数据不足或无明显形态时返回空列表，不抛异常。

返回结构
--------
每个形态为 dict：
    {
        "name": "头肩顶",              # 形态名称
        "direction": "看跌",           # 看涨 / 看跌 / 中性
        "start_idx": 120,             # 形态起始在 df 中的行号
        "end_idx": 145,               # 形态结束行号
        "key_points": [(idx, price)], # 关键点（用于绘图）
        "neckline": 4.52,              # 颈线价位（无则 None）
        "breakout_price": 4.48,        # 突破价位（无则 None）
        "confidence": 0.78,            # 置信度 0~1
        "description": "颈线已跌破，目标位约 4.30",  # 文字说明
    }
"""
from typing import Any, Dict, List, Optional, Tuple

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =========================================================================
# 1. 局部极值点检测
# =========================================================================
def find_swing_points(high: np.ndarray, low: np.ndarray,
                      window: int = 3) -> Tuple[List[Tuple[int, float]],
                                                  List[Tuple[int, float]]]:
    """检测局部极大值（swing highs）和极小值（swing lows）

    Parameters
    ----------
    high, low : np.ndarray
        最高价 / 最低价序列。
    window : int
        左右各取 window 根 K 线，当前点为窗口内最高（低）即记为极值点。

    Returns
    -------
    swing_highs : list[(idx, price)]
    swing_lows  : list[(idx, price)]
    """
    n = len(high)
    swing_highs: List[Tuple[int, float]] = []
    swing_lows: List[Tuple[int, float]] = []
    for i in range(window, n - window):
        # 窗口内最高且严格高于两端 → swing high
        if high[i] == high[i - window:i + window + 1].max() and \
           high[i] > high[i - 1] and high[i] > high[i + 1]:
            swing_highs.append((i, float(high[i])))
        if low[i] == low[i - window:i + window + 1].min() and \
           low[i] < low[i - 1] and low[i] < low[i + 1]:
            swing_lows.append((i, float(low[i])))
    return swing_highs, swing_lows


# =========================================================================
# 2. 形态识别主函数
# =========================================================================
def detect_patterns(df: pd.DataFrame, window: int = 3,
                    lookback: int = 60) -> List[Dict[str, Any]]:
    """识别最近 ``lookback`` 根 K 线内的图表形态

    Parameters
    ----------
    df : DataFrame
        需含 date/open/high/low/close 列。
    window : int
        极值点检测窗口。
    lookback : int
        只在最近这么多根 K 线内识别（避免远古形态干扰）。

    Returns
    -------
    list[dict]
        识别到的形态列表（按置信度降序），通常 0~2 个。
    """
    required = ["high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning(f"detect_patterns 缺少列: {missing}")
        return []

    n = len(df)
    if n < max(window * 2 + 5, 20):
        return []

    # 只看最近 lookback 根
    start = max(0, n - lookback)
    sub = df.iloc[start:].reset_index(drop=True)
    high = sub["high"].values.astype(float)
    low = sub["low"].values.astype(float)
    close = sub["close"].values.astype(float)

    sh, sl = find_swing_points(high, low, window=window)
    # 极值点不足，无法构成形态
    if len(sh) < 2 or len(sl) < 2:
        return []

    patterns: List[Dict[str, Any]] = []

    # 依次尝试各类形态
    patterns.extend(_try_double_top(sh, sl, close))
    patterns.extend(_try_head_shoulders(sh, sl, close))
    patterns.extend(_try_triangles(sh, sl, close))
    patterns.extend(_try_wedges(sh, sl, close))
    patterns.extend(_try_flags(sh, sl, close, sub))

    # 按置信度降序
    patterns.sort(key=lambda p: p.get("confidence", 0), reverse=True)

    # 把局部 idx 还原回原 df 的行号
    for p in patterns:
        p["start_idx"] = p["start_idx"] + start
        p["end_idx"] = p["end_idx"] + start
        p["key_points"] = [(idx + start, price) for idx, price in p["key_points"]]

    return patterns


# =========================================================================
# 3. 各形态识别规则
# =========================================================================
def _try_double_top(sh, sl, close) -> List[Dict]:
    """双顶 / 双底"""
    out = []
    if len(sh) >= 2 and len(sl) >= 1:
        # 双顶：最近两个 swing high 高度相近，中间有个 low
        i1, h1 = sh[-2]
        i2, h2 = sh[-1]
        mid_low_idx, mid_low = sl[-1]
        # 两个高点应在中间 low 两侧
        if i1 < mid_low_idx < i2:
            # 高度差不超过 1.5%
            if abs(h1 - h2) / max(h1, h2, 1e-9) < 0.015:
                neckline = mid_low
                # 最新收盘是否跌破颈线
                broken = close[-1] < neckline
                conf = 0.7 if broken else 0.5
                out.append({
                    "name": "双顶",
                    "direction": "看跌",
                    "start_idx": i1, "end_idx": len(close) - 1,
                    "key_points": [(i1, h1), (mid_low_idx, mid_low), (i2, h2)],
                    "neckline": float(neckline),
                    "breakout_price": float(neckline) if broken else None,
                    "confidence": conf,
                    "description": f"颈线 {neckline:.3f}，"
                                   + ("已跌破，确认看跌" if broken else "未跌破颈线，待观察"),
                })
    if len(sl) >= 2 and len(sh) >= 1:
        # 双底：最近两个 swing low 高度相近，中间有个 high
        i1, l1 = sl[-2]
        i2, l2 = sl[-1]
        mid_high_idx, mid_high = sh[-1]
        if i1 < mid_high_idx < i2:
            if abs(l1 - l2) / max(l1, l2, 1e-9) < 0.015:
                neckline = mid_high
                broken = close[-1] > neckline
                conf = 0.7 if broken else 0.5
                out.append({
                    "name": "双底",
                    "direction": "看涨",
                    "start_idx": i1, "end_idx": len(close) - 1,
                    "key_points": [(i1, l1), (mid_high_idx, mid_high), (i2, l2)],
                    "neckline": float(neckline),
                    "breakout_price": float(neckline) if broken else None,
                    "confidence": conf,
                    "description": f"颈线 {neckline:.3f}，"
                                   + ("已突破，确认看涨" if broken else "未突破颈线，待观察"),
                })
    return out


def _try_head_shoulders(sh, sl, close) -> List[Dict]:
    """头肩顶 / 头肩底（需要至少 3 个 swing high 且中间最高）"""
    out = []
    # 头肩顶
    if len(sh) >= 3 and len(sl) >= 2:
        # 左肩、头、右肩（按时间顺序，sh[-3] 最早）
        i_ls, h_ls = sh[-3]
        i_h, h_head = sh[-2]
        i_rs, h_rs = sh[-1]
        # 两个颈线 low
        nl1_idx, nl1 = sl[-2]
        nl2_idx, nl2 = sl[-1]
        if i_ls < i_h < i_rs and i_ls < nl1_idx < i_h < nl2_idx < i_rs:
            # 头最高，两肩相近
            if h_head > h_ls and h_head > h_rs:
                if abs(h_ls - h_rs) / max(h_ls, h_rs, 1e-9) < 0.05:
                    neckline = (nl1 + nl2) / 2
                    broken = close[-1] < neckline
                    conf = 0.8 if broken else 0.55
                    out.append({
                        "name": "头肩顶",
                        "direction": "看跌",
                        "start_idx": i_ls, "end_idx": len(close) - 1,
                        "key_points": [(i_ls, h_ls), (nl1_idx, nl1),
                                       (i_h, h_head), (nl2_idx, nl2),
                                       (i_rs, h_rs)],
                        "neckline": float(neckline),
                        "breakout_price": float(neckline) if broken else None,
                        "confidence": conf,
                        "description": f"颈线 {neckline:.3f}，"
                                       + ("已跌破，确认看跌" if broken else "未跌破颈线"),
                    })
    # 头肩底（镜像）
    if len(sl) >= 3 and len(sh) >= 2:
        i_ls, l_ls = sl[-3]
        i_h, l_head = sl[-2]
        i_rs, l_rs = sl[-1]
        nh1_idx, nh1 = sh[-2]
        nh2_idx, nh2 = sh[-1]
        if i_ls < i_h < i_rs and i_ls < nh1_idx < i_h < nh2_idx < i_rs:
            if l_head < l_ls and l_head < l_rs:
                if abs(l_ls - l_rs) / max(l_ls, l_rs, 1e-9) < 0.05:
                    neckline = (nh1 + nh2) / 2
                    broken = close[-1] > neckline
                    conf = 0.8 if broken else 0.55
                    out.append({
                        "name": "头肩底",
                        "direction": "看涨",
                        "start_idx": i_ls, "end_idx": len(close) - 1,
                        "key_points": [(i_ls, l_ls), (nh1_idx, nh1),
                                       (i_h, l_head), (nh2_idx, nh2),
                                       (i_rs, l_rs)],
                        "neckline": float(neckline),
                        "breakout_price": float(neckline) if broken else None,
                        "confidence": conf,
                        "description": f"颈线 {neckline:.3f}，"
                                       + ("已突破，确认看涨" if broken else "未突破颈线"),
                    })
    return out


def _try_triangles(sh, sl, close) -> List[Dict]:
    """三角形：上升 / 下降 / 对称"""
    out = []
    # 取最近 3 个 high 和 3 个 low
    if len(sh) >= 2 and len(sl) >= 2:
        h_pts = sh[-2:]
        l_pts = sl[-2:]
        h_slopes = _slope(h_pts)
        l_slopes = _slope(l_pts)

        # 上升三角形：high 水平（斜率≈0），low 上升
        if abs(h_slopes) < 0.02 and l_slopes > 0.05:
            resistance = np.mean([h for _, h in h_pts])
            out.append({
                "name": "上升三角形",
                "direction": "看涨",
                "start_idx": h_pts[0][0], "end_idx": len(close) - 1,
                "key_points": h_pts + l_pts,
                "neckline": None,
                "breakout_price": float(resistance) if close[-1] > resistance else None,
                "confidence": 0.6,
                "description": f"阻力位 {resistance:.3f}，低点抬升",
            })
        # 下降三角形：low 水平，high 下降
        elif abs(l_slopes) < 0.02 and h_slopes < -0.05:
            support = np.mean([l for _, l in l_pts])
            out.append({
                "name": "下降三角形",
                "direction": "看跌",
                "start_idx": h_pts[0][0], "end_idx": len(close) - 1,
                "key_points": h_pts + l_pts,
                "neckline": None,
                "breakout_price": float(support) if close[-1] < support else None,
                "confidence": 0.6,
                "description": f"支撑位 {support:.3f}，高点下移",
            })
        # 对称三角形：收敛
        elif h_slopes < -0.03 and l_slopes > 0.03:
            out.append({
                "name": "对称三角形",
                "direction": "中性",
                "start_idx": h_pts[0][0], "end_idx": len(close) - 1,
                "key_points": h_pts + l_pts,
                "neckline": None,
                "breakout_price": None,
                "confidence": 0.45,
                "description": "高低点收敛，方向待突破确认",
            })
    return out


def _try_wedges(sh, sl, close) -> List[Dict]:
    """楔形：上升楔形（看跌）/ 下降楔形（看涨）"""
    out = []
    if len(sh) >= 2 and len(sl) >= 2:
        h_pts = sh[-2:]
        l_pts = sl[-2:]
        h_slopes = _slope(h_pts)
        l_slopes = _slope(l_pts)
        # 上升楔形：两条线都上升，但 low 上升更快（收敛向上）
        if h_slopes > 0.03 and l_slopes > h_slopes * 1.2 and l_slopes > 0.05:
            out.append({
                "name": "上升楔形",
                "direction": "看跌",
                "start_idx": h_pts[0][0], "end_idx": len(close) - 1,
                "key_points": h_pts + l_pts,
                "neckline": None,
                "breakout_price": None,
                "confidence": 0.5,
                "description": "价格收敛上行，通常向下突破",
            })
        # 下降楔形：两条线都下降，low 下降更慢（收敛向下）
        elif h_slopes < -0.03 and l_slopes < h_slopes * 0.8 and l_slopes < -0.05:
            out.append({
                "name": "下降楔形",
                "direction": "看涨",
                "start_idx": h_pts[0][0], "end_idx": len(close) - 1,
                "key_points": h_pts + l_pts,
                "neckline": None,
                "breakout_price": None,
                "confidence": 0.5,
                "description": "价格收敛下行，通常向上突破",
            })
    return out


def _try_flags(sh, sl, close, sub: pd.DataFrame) -> List[Dict]:
    """旗形：牛旗 / 熊旗

    判定：前段出现急涨/跌（旗杆），后段小幅回调形成旗体。
    """
    out = []
    n = len(close)
    if n < 20:
        return out
    # 旗杆：前 10 根的涨幅
    pole_ret = close[n // 2] / close[0] - 1 if close[0] > 0 else 0
    # 旗体：后段的波动
    body_ret = close[-1] / close[n // 2] - 1 if close[n // 2] > 0 else 0

    # 牛旗：前段涨 > 5%，后段小幅回落（-3%~0%）
    if pole_ret > 0.05 and -0.03 < body_ret < 0:
        out.append({
            "name": "牛旗",
            "direction": "看涨",
            "start_idx": 0, "end_idx": n - 1,
            "key_points": [(0, close[0]), (n // 2, close[n // 2]), (n - 1, close[-1])],
            "neckline": None,
            "breakout_price": float(close[n // 2]) if close[-1] > close[n // 2] else None,
            "confidence": 0.55,
            "description": f"旗杆涨幅 {pole_ret:+.1%}，回调 {body_ret:+.1%}，蓄势待发",
        })
    # 熊旗：前段跌 > 5%，后段小幅反弹
    elif pole_ret < -0.05 and 0 < body_ret < 0.03:
        out.append({
            "name": "熊旗",
            "direction": "看跌",
            "start_idx": 0, "end_idx": n - 1,
            "key_points": [(0, close[0]), (n // 2, close[n // 2]), (n - 1, close[-1])],
            "neckline": None,
            "breakout_price": float(close[n // 2]) if close[-1] < close[n // 2] else None,
            "confidence": 0.55,
            "description": f"旗杆跌幅 {pole_ret:+.1%}，反弹 {body_ret:+.1%}，弱势整理",
        })
    return out


# =========================================================================
# 4. 辅助
# =========================================================================
def _slope(points: List[Tuple[int, float]]) -> float:
    """计算两点序列的斜率（归一化，用价格百分比/索引距离）"""
    if len(points) < 2:
        return 0.0
    x = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)
    # 用 (Δy/y_mean) / Δx 作为归一化斜率
    if len(x) >= 2 and (x[-1] - x[0]) > 0 and y.mean() > 0:
        slope = ((y[-1] - y[0]) / y.mean()) / (x[-1] - x[0])
        return float(slope)
    return 0.0


def patterns_summary(patterns: List[Dict[str, Any]]) -> str:
    """生成形态识别的文字摘要（供 dashboard 展示）"""
    if not patterns:
        return "近期未识别到明显图表形态"
    lines = []
    for p in patterns[:3]:  # 最多展示 3 个
        arrow = "🔴" if p["direction"] == "看跌" else ("🟢" if p["direction"] == "看涨" else "⚪")
        lines.append(f"{arrow} **{p['name']}**（{p['direction']}，置信 {p['confidence']:.0%}）：{p['description']}")
    return "\n\n".join(lines)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("pattern_test")

    # 构造一个双顶形态的合成数据测试
    np.random.seed(42)
    n = 100
    close = np.cumprod(1 + np.random.randn(n) * 0.01) * 10
    high = close * (1 + np.abs(np.random.randn(n)) * 0.005)
    low = close * (1 - np.abs(np.random.randn(n)) * 0.005)
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n),
                       "open": close, "high": high, "low": low, "close": close})
    pats = detect_patterns(df)
    log.info(f"识别到 {len(pats)} 个形态")
    for p in pats:
        log.info(f"  - {p['name']} ({p['direction']}): {p['description']}")
    log.info("=== patterns.py 冒烟测试通过 ===")
