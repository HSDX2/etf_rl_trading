"""支撑/阻力位识别模块

参考 KairoTrend 的 support/resistance 识别思路，用两种互补方法检测关键价格水平：

1. **swing 聚类法**：找出近期的 swing high/low，把价格接近的水平聚成"簇"，
   簇内点数越多 = 越关键。
2. **成交密集区法**（Volume Profile）：按价格区间统计成交量，成交量峰值 =
   密集成交区，往往是强支撑/阻力。

最终把两种方法的结果合并，去重后按强度排序。

返回结构
--------
- ``find_support_resistance(df, ...)`` : 返回关键水平列表
- ``levels_summary(levels)``           : 文字摘要
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)

# 复用 patterns.py 的 swing 点检测
from analysis.patterns import find_swing_points


# =========================================================================
# 1. swing 聚类法
# =========================================================================
def _cluster_levels(
    points: List[Tuple[int, float]],
    tolerance: float = 0.01,
) -> List[Dict[str, Any]]:
    """把价格接近的 swing 点聚成一簇

    Parameters
    ----------
    points : list[(idx, price)]
    tolerance : float
        价格相近的容差（比例），默认 1%。

    Returns
    -------
    list[dict]
        每簇：{price, count, indices, strength}
    """
    if not points:
        return []

    # 按价格排序
    sorted_pts = sorted(points, key=lambda x: x[1])
    clusters: List[Dict[str, Any]] = []
    current_cluster: List[Tuple[int, float]] = []

    for idx, price in sorted_pts:
        if not current_cluster:
            current_cluster.append((idx, price))
            continue
        # 与当前簇均价比较
        avg_price = np.mean([p for _, p in current_cluster])
        if abs(price - avg_price) / avg_price <= tolerance:
            current_cluster.append((idx, price))
        else:
            clusters.append(_make_cluster(current_cluster))
            current_cluster = [(idx, price)]

    if current_cluster:
        clusters.append(_make_cluster(current_cluster))

    return clusters


def _make_cluster(pts: List[Tuple[int, float]]) -> Dict[str, Any]:
    """构造一个簇 dict"""
    prices = [p for _, p in pts]
    return {
        "price": round(float(np.mean(prices)), ) if len(prices) <= 1 else round(float(np.mean(prices)), 4),
        "count": len(pts),
        "indices": [i for i, _ in pts],
        "strength": len(pts),  # 簇内点数 = 强度
        "method": "swing",
    }


# =========================================================================
# 2. 成交密集区法（简易 Volume Profile）
# =========================================================================
def _volume_profile_levels(
    df: pd.DataFrame,
    n_bins: int = 30,
    lookback: int = 120,
) -> List[Dict[str, Any]]:
    """按价格区间统计成交量，找出成交密集区

    Parameters
    ----------
    df : DataFrame
        需含 high/low/close/volume。
    n_bins : int
        价格分桶数。
    lookback : int
        只看最近这么多根 K 线。

    Returns
    -------
    list[dict]
        成交量 Top 3 的价格区间。
    """
    if df is None or df.empty or len(df) < 10:
        return []

    required = {"high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        return []

    sub = df.tail(lookback)
    low_min = float(sub["low"].min())
    high_max = float(sub["high"].max())
    if high_max <= low_min:
        return []

    # 价格分桶
    bins = np.linspace(low_min, high_max, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    # 每根 K 线的成交量按 (high-low) 范围分配到各桶
    vol_profile = np.zeros(n_bins)
    for _, row in sub.iterrows():
        h, l, v = float(row["high"]), float(row["low"]), float(row["volume"])
        if h <= l or v <= 0:
            continue
        # 找到这根 K 线覆盖的桶
        idx_lo = np.searchsorted(bins, l, side="right") - 1
        idx_hi = np.searchsorted(bins, h, side="right") - 1
        idx_lo = max(0, idx_lo)
        idx_hi = min(n_bins - 1, idx_hi)
        if idx_hi >= idx_lo:
            # 均匀分配
            vol_profile[idx_lo:idx_hi + 1] += v / (idx_hi - idx_lo + 1)

    # 成交量 Top 3
    top_n = min(3, n_bins)
    top_indices = np.argsort(vol_profile)[-top_n:][::-1]

    total_vol = vol_profile.sum()
    levels = []
    for i in top_indices:
        if vol_profile[i] <= 0:
            continue
        levels.append({
            "price": round(float(bin_centers[i]), 4),
            "count": int(vol_profile[i]),
            "indices": [],
            "strength": float(vol_profile[i] / total_vol) if total_vol > 0 else 0.0,
            "method": "volume_profile",
        })

    return levels


# =========================================================================
# 3. 主函数：合并两种方法
# =========================================================================
def find_support_resistance(
    df: pd.DataFrame,
    window: int = 3,
    lookback: int = 120,
    tolerance: float = 0.015,
    n_levels: int = 5,
) -> Dict[str, Any]:
    """识别支撑/阻力位

    Parameters
    ----------
    df : DataFrame
        需含 high/low/close/volume。
    window : int
        swing 点检测窗口。
    lookback : int
        只看最近这么多根 K 线。
    tolerance : float
        swing 聚类容差（比例）。
    n_levels : int
        返回的最大水平数。

    Returns
    -------
    dict
        - levels: list[dict]，每个 {price, type(support/resistance), strength, method, count}
        - resistance: list[float]，按价格降序
        - support: list[float]，按价格降序
        - current_price: 最新收盘价
    """
    if df is None or df.empty or len(df) < 20:
        return {"levels": [], "resistance": [], "support": [], "current_price": 0.0}

    sub = df.tail(lookback).reset_index(drop=True)
    current_price = float(sub["close"].iloc[-1])

    high = sub["high"].values.astype(float)
    low = sub["low"].values.astype(float)

    # ---- swing 聚类 ----
    sh, sl = find_swing_points(high, low, window=window)
    swing_high_clusters = _cluster_levels(sh, tolerance=tolerance)
    swing_low_clusters = _cluster_levels(sl, tolerance=tolerance)

    # ---- 成交密集区 ----
    vp_levels = _volume_profile_levels(df, n_bins=30, lookback=lookback)

    # ---- 合并所有水平 ----
    all_levels: List[Dict[str, Any]] = []

    # swing high 簇 → 阻力
    for c in swing_high_clusters:
        if c["price"] > current_price:
            all_levels.append({
                "price": c["price"],
                "type": "resistance",
                "strength": c["strength"] + 1,  # swing 加权
                "method": "swing_high",
                "count": c["count"],
            })
        else:
            all_levels.append({
                "price": c["price"],
                "type": "support",
                "strength": c["strength"] + 1,
                "method": "swing_low",  # swing high 在价格下方也算支撑
                "count": c["count"],
            })

    # swing low 簇 → 支撑
    for c in swing_low_clusters:
        if c["price"] < current_price:
            all_levels.append({
                "price": c["price"],
                "type": "support",
                "strength": c["strength"] + 1,
                "method": "swing_low",
                "count": c["count"],
            })
        else:
            all_levels.append({
                "price": c["price"],
                "type": "resistance",
                "strength": c["strength"] + 1,
                "method": "swing_high",
                "count": c["count"],
            })

    # 成交密集区：在当前价上方 = 阻力，下方 = 支撑
    for vp in vp_levels:
        vp_type = "resistance" if vp["price"] > current_price else "support"
        all_levels.append({
            "price": vp["price"],
            "type": vp_type,
            "strength": vp["strength"] * 10,  # 成交密集区加权
            "method": "volume_profile",
            "count": vp["count"],
        })

    # ---- 合并相近水平 ----
    all_levels.sort(key=lambda x: x["price"])
    merged: List[Dict[str, Any]] = []
    for lv in all_levels:
        if not merged:
            merged.append(lv)
            continue
        last = merged[-1]
        if last["type"] == lv["type"] and \
           abs(lv["price"] - last["price"]) / last["price"] <= tolerance:
            # 合并：取均值，强度相加
            last["price"] = round((last["price"] + lv["price"]) / 2, 4)
            last["strength"] += lv["strength"]
            last["method"] = last["method"] + "+" + lv["method"]
        else:
            merged.append(lv)

    # ---- 按强度排序，取 Top N ----
    merged.sort(key=lambda x: x["strength"], reverse=True)
    merged = merged[:n_levels]

    # 按价格重新排
    merged.sort(key=lambda x: x["price"], reverse=True)

    resistance = [lv["price"] for lv in merged if lv["type"] == "resistance"]
    support = [lv["price"] for lv in merged if lv["type"] == "support"]

    # 最近的支撑/阻力（供 risk_manager 用）
    nearest_resistance = min(resistance, key=lambda p: abs(p - current_price)) if resistance else None
    nearest_support = max(support, key=lambda p: abs(p - current_price)) if support else None

    return {
        "levels": merged,
        "resistance": resistance,
        "support": support,
        "current_price": current_price,
        "nearest_resistance": nearest_resistance,
        "nearest_support": nearest_support,
    }


# =========================================================================
# 4. 文字摘要
# =========================================================================
def levels_summary(result: Dict[str, Any]) -> str:
    """格式化支撑/阻力摘要"""
    if not result or not result.get("levels"):
        return "⚠️ 数据不足，无法识别支撑/阻力位"

    cp = result["current_price"]
    lines = [f"📌 当前价 **{cp:.4f}**", "", "| 价格 | 类型 | 强度 | 方法 |", "|---|---|---|---|"]
    for lv in result["levels"]:
        icon = "🛑 阻力" if lv["type"] == "resistance" else "🟢 支撑"
        lines.append(
            f"| {lv['price']:.4f} | {icon} | {lv['strength']:.1f} | {lv['method']} |"
        )
    return "\n".join(lines)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("sr_test")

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

    result = find_support_resistance(df, lookback=120, n_levels=6)
    log.info("\n" + levels_summary(result))
    log.info(f"nearest_resistance: {result['nearest_resistance']}")
    log.info(f"nearest_support: {result['nearest_support']}")
    log.info("=== support_resistance.py 冒烟测试通过 ===")
