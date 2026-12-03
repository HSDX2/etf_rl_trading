"""板块轮动 & 市场热力图模块

基于新浪财经行业板块数据，实现：
1. 板块排名（涨幅榜、资金流向榜、活跃度榜）
2. 市场热力图（涨跌分布、涨跌比）
3. 板块轮动分析（强势/弱势板块识别）

数据来源：Akshare stock_sector_spot（新浪财经行业板块）

主要接口
--------
- :func:`fetch_sector_data`       获取行业板块数据
- :func:`sector_rankings`         板块排名
- :func:`market_breadth`          市场宽度指标
- :func:`rotation_summary`        轮动分析摘要
- :func:`format_sector_table`     格式化展示表格
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# 第三方依赖
try:
    import akshare as ak
    _HAS_AKSHARE = True
except ImportError:
    _HAS_AKSHARE = False


# =========================================================================
# 1. 数据获取
# =========================================================================
def fetch_sector_data(source: str = "sina") -> pd.DataFrame:
    """获取行业板块数据

    Parameters
    ----------
    source : str
        数据源："sina"（新浪）或 "ths"（同花顺）

    Returns
    -------
    pandas.DataFrame
        行业板块数据表。
    """
    if not _HAS_AKSHARE:
        logger.error("Akshare 未安装")
        return pd.DataFrame()

    try:
        if source == "sina":
            return _fetch_from_sina()
        elif source == "ths":
            return _fetch_from_ths()
        else:
            logger.warning(f"未知数据源: {source}，使用新浪")
            return _fetch_from_sina()
    except Exception as e:
        logger.warning(f"获取板块数据失败（{source}）: {e}")
        # 尝试备用数据源
        if source == "sina":
            try:
                return _fetch_from_ths()
            except Exception as e2:
                logger.error(f"备用数据源也失败: {e2}")
        elif source == "ths":
            try:
                return _fetch_from_sina()
            except Exception as e2:
                logger.error(f"备用数据源也失败: {e2}")
        return pd.DataFrame()


def _fetch_from_sina() -> pd.DataFrame:
    """从新浪财经获取行业板块数据"""
    df = ak.stock_sector_spot()
    if df is None or df.empty:
        return pd.DataFrame()

    # 标准化列名
    rename_map = {
        "板块": "sector_name",
        "公司家数": "company_count",
        "平均价格": "avg_price",
        "涨跌额": "change",
        "涨跌幅": "change_pct",
        "总成交量": "total_volume",
        "总成交额": "total_amount",
        "股票代码": "leading_code",
        "个股-涨跌幅": "leading_pct",
        "个股-当前价": "leading_price",
        "个股-涨跌额": "leading_change",
        "股票名称": "leading_name",
        "label": "sector_label",
    }
    df = df.rename(columns=rename_map)

    # 添加市场宽度指标
    # 新浪数据没有直接的上涨/下跌家数，需要估算
    # 使用涨跌幅的正负来推断
    df["up_count"] = 0  # 新浪没有直接提供
    df["down_count"] = 0

    # 转换数值列
    for col in ["change_pct", "change", "avg_price", "total_volume", "total_amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 计算相对强度（z-score）
    if "change_pct" in df.columns:
        mean_pct = df["change_pct"].mean()
        std_pct = df["change_pct"].std()
        if std_pct > 0:
            df["rs_score"] = (df["change_pct"] - mean_pct) / std_pct
        else:
            df["rs_score"] = 0.0

    # 计算成交额排名百分位
    if "total_amount" in df.columns:
        df["amount_rank"] = df["total_amount"].rank(pct=True)

    df["data_source"] = "sina"
    df["fetch_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return df


def _fetch_from_ths() -> pd.DataFrame:
    """从同花顺获取行业板块数据"""
    df = ak.stock_board_industry_summary_ths()
    if df is None or df.empty:
        return pd.DataFrame()

    # 标准化列名
    rename_map = {
        "板块": "sector_name",
        "涨跌幅": "change_pct",
        "总成交量": "total_volume",
        "总成交额": "total_amount",
        "净流入": "net_inflow",
        "上涨家数": "up_count",
        "下跌家数": "down_count",
        "领涨股": "leading_name",
        "领涨股-最新价": "leading_price",
        "领涨股-涨跌幅": "leading_pct",
    }
    df = df.rename(columns=rename_map)

    # 转换数值列
    for col in ["change_pct", "total_volume", "total_amount", "net_inflow",
                "up_count", "down_count", "leading_price", "leading_pct"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 计算相对强度
    if "change_pct" in df.columns:
        mean_pct = df["change_pct"].mean()
        std_pct = df["change_pct"].std()
        if std_pct > 0:
            df["rs_score"] = (df["change_pct"] - mean_pct) / std_pct
        else:
            df["rs_score"] = 0.0

    # 计算成交额排名百分位
    if "total_amount" in df.columns:
        df["amount_rank"] = df["total_amount"].rank(pct=True)

    # 计算净流入排名百分位
    if "net_inflow" in df.columns:
        df["inflow_rank"] = df["net_inflow"].rank(pct=True)

    df["data_source"] = "ths"
    df["fetch_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return df


# =========================================================================
# 2. 板块排名
# =========================================================================
def sector_rankings(
    df: pd.DataFrame,
    sort_by: str = "change_pct",
    ascending: bool = False,
    top_n: int = 10,
) -> pd.DataFrame:
    """板块排名

    Parameters
    ----------
    df : DataFrame
        fetch_sector_data() 的输出。
    sort_by : str
        排序字段："change_pct"（涨跌幅）、"total_amount"（成交额）、"net_inflow"（净流入）
    ascending : bool
        是否升序排列。
    top_n : int
        返回前 N 个板块。

    Returns
    -------
    pandas.DataFrame
        排名后的板块数据。
    """
    if df.empty:
        return df

    valid_cols = ["change_pct", "total_amount", "net_inflow", "rs_score"]
    sort_col = sort_by if sort_by in valid_cols else "change_pct"

    if sort_col not in df.columns:
        logger.warning(f"排序字段 {sort_col} 不存在，使用 change_pct")
        sort_col = "change_pct"

    result = df.sort_values(sort_col, ascending=ascending).head(top_n)
    return result.reset_index(drop=True)


# =========================================================================
# 3. 市场宽度指标
# =========================================================================
def market_breadth(df: pd.DataFrame) -> Dict[str, Any]:
    """计算市场宽度指标

    Parameters
    ----------
    df : DataFrame
        fetch_sector_data() 的输出。

    Returns
    -------
    dict
        - ``sector_count``: 板块总数
        - ``up_count``: 上涨板块数
        - ``down_count``: 下跌板块数
        - ``flat_count``: 平盘板块数
        - ``up_ratio``: 上涨比例
        - ``avg_change``: 平均涨跌幅
        - ``median_change``: 中位数涨跌幅
        - ``limit_up``: 涨停板块数（>9%）
        - ``limit_down``: 跌停板块数（<-9%）
        - ``breadth_score``: 市场宽度评分（0-100）
        - ``sentiment``: 情绪判断
    """
    if df.empty:
        return {
            "sector_count": 0, "up_count": 0, "down_count": 0,
            "flat_count": 0, "up_ratio": 0.0, "avg_change": 0.0,
            "median_change": 0.0, "limit_up": 0, "limit_down": 0,
            "breadth_score": 50.0, "sentiment": "数据不足",
        }

    change_col = "change_pct"
    if change_col not in df.columns:
        return {
            "sector_count": len(df), "up_count": 0, "down_count": 0,
            "flat_count": 0, "up_ratio": 0.0, "avg_change": 0.0,
            "median_change": 0.0, "limit_up": 0, "limit_down": 0,
            "breadth_score": 50.0, "sentiment": "数据不足",
        }

    changes = df[change_col].dropna()
    up = changes[changes > 0]
    down = changes[changes < 0]
    flat = changes[changes == 0]

    sector_count = len(changes)
    up_count = len(up)
    down_count = len(down)
    flat_count = len(flat)
    up_ratio = up_count / sector_count if sector_count > 0 else 0.0
    avg_change = changes.mean()
    median_change = changes.median()
    limit_up = len(changes[changes > 9.0])
    limit_down = len(changes[changes < -9.0])

    # 市场宽度评分（0-100）
    # 50 为中性，>70 强势，<30 弱势
    if sector_count > 0:
        breadth_score = up_ratio * 100
    else:
        breadth_score = 50.0

    # 情绪判断
    if breadth_score >= 75:
        sentiment = "强势"
    elif breadth_score >= 60:
        sentiment = "偏多"
    elif breadth_score >= 40:
        sentiment = "中性"
    elif breadth_score >= 25:
        sentiment = "偏空"
    else:
        sentiment = "弱势"

    return {
        "sector_count": sector_count,
        "up_count": up_count,
        "down_count": down_count,
        "flat_count": flat_count,
        "up_ratio": up_ratio,
        "avg_change": avg_change,
        "median_change": median_change,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "breadth_score": breadth_score,
        "sentiment": sentiment,
    }


# =========================================================================
# 4. 轮动分析摘要
# =========================================================================
def rotation_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """板块轮动分析摘要

    Parameters
    ----------
    df : DataFrame
        fetch_sector_data() 的输出。

    Returns
    -------
    dict
        - ``top_sectors``: 最强板块 Top 5
        - ``bottom_sectors``: 最弱板块 Bottom 5
        - ``rotation_signal``: 轮动信号
        - ``headline``: 一句话摘要
        - ``breadth``: 市场宽度指标
    """
    if df.empty:
        return {
            "top_sectors": [], "bottom_sectors": [],
            "rotation_signal": "无数据",
            "headline": "无有效板块数据",
            "breadth": {},
        }

    # 最强板块
    top5 = df.nlargest(5, "change_pct")
    top_sectors = []
    for _, row in top5.iterrows():
        top_sectors.append({
            "name": row["sector_name"],
            "change_pct": row["change_pct"],
            "amount": row.get("total_amount", 0),
            "leading": row.get("leading_name", ""),
        })

    # 最弱板块
    bottom5 = df.nsmallest(5, "change_pct")
    bottom_sectors = []
    for _, row in bottom5.iterrows():
        bottom_sectors.append({
            "name": row["sector_name"],
            "change_pct": row["change_pct"],
            "amount": row.get("total_amount", 0),
            "leading": row.get("leading_name", ""),
        })

    # 轮动信号
    breadth = market_breadth(df)
    if breadth["breadth_score"] >= 70:
        rotation_signal = "普涨"
    elif breadth["breadth_score"] >= 55:
        rotation_signal = "结构性行情"
    elif breadth["breadth_score"] >= 45:
        rotation_signal = "震荡轮动"
    elif breadth["breadth_score"] >= 30:
        rotation_signal = "分化下跌"
    else:
        rotation_signal = "普跌"

    # 一句话摘要
    parts = []
    parts.append(f"共 {breadth['sector_count']} 个行业")
    parts.append(f"上涨 {breadth['up_count']} 家")
    parts.append(f"下跌 {breadth['down_count']} 家")
    parts.append(f"情绪: {breadth['sentiment']}")
    parts.append(f"信号: {rotation_signal}")

    if top_sectors:
        parts.append(f"领涨: {top_sectors[0]['name']} {top_sectors[0]['change_pct']:+.2f}%")
    if bottom_sectors:
        parts.append(f"领跌: {bottom_sectors[0]['name']} {bottom_sectors[0]['change_pct']:+.2f}%")

    headline = " | ".join(parts)

    return {
        "top_sectors": top_sectors,
        "bottom_sectors": bottom_sectors,
        "rotation_signal": rotation_signal,
        "headline": headline,
        "breadth": breadth,
    }


# =========================================================================
# 5. 格式化输出
# =========================================================================
def format_sector_table(
    df: pd.DataFrame,
    sort_by: str = "change_pct",
    top_n: int = 20,
) -> pd.DataFrame:
    """格式化板块展示表格

    Parameters
    ----------
    df : DataFrame
        fetch_sector_data() 的输出。
    sort_by : str
        排序字段。
    top_n : int
        显示前 N 个。

    Returns
    -------
    pandas.DataFrame
        格式化后的展示用表格。
    """
    if df.empty:
        return pd.DataFrame()

    # 排序
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)

    display = df.head(top_n).copy()

    # 格式化各列
    result = pd.DataFrame()
    result["板块"] = display["sector_name"]
    result["涨跌幅"] = display["change_pct"].apply(lambda x: f"{x:+.2f}%")
    result["成交额(亿)"] = (display["total_amount"] / 1e8).apply(
        lambda x: f"{x:,.1f}" if pd.notna(x) else "-"
    )

    if "net_inflow" in display.columns:
        result["净流入(亿)"] = (display["net_inflow"] / 1e8).apply(
            lambda x: f"{x:+.2f}" if pd.notna(x) else "-"
        )

    if "up_count" in display.columns and "down_count" in display.columns:
        result["上涨/下跌"] = display.apply(
            lambda r: f"{r['up_count']}/{r['down_count']}", axis=1
        )

    if "leading_name" in display.columns:
        result["领涨股"] = display.apply(
            lambda r: f"{r['leading_name']} ({r.get('leading_pct', 0):+.1f}%)"
            if pd.notna(r.get("leading_name")) else "-",
            axis=1,
        )

    if "rs_score" in display.columns:
        result["相对强度"] = display["rs_score"].apply(lambda x: f"{x:+.2f}σ")

    return result.reset_index(drop=True)


# =========================================================================
# 6. 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("sector_heatmap_test")

    log.info("=== 板块轮动 & 热力图 冒烟测试 ===")

    # 获取数据
    log.info("正在获取新浪行业板块数据...")
    df = fetch_sector_data("sina")

    if not df.empty:
        log.info(f"获取成功 {len(df)} 个行业板块")

        # 市场宽度
        breadth = market_breadth(df)
        log.info(f"\n📊 市场宽度:")
        log.info(f"  板块总数: {breadth['sector_count']}")
        log.info(f"  上涨: {breadth['up_count']} 家 ({breadth['up_ratio']:.1%})")
        log.info(f"  下跌: {breadth['down_count']} 家")
        log.info(f"  平均涨幅: {breadth['avg_change']:+.2f}%")
        log.info(f"  涨停: {breadth['limit_up']} 个 | 跌停: {breadth['limit_down']} 个")
        log.info(f"  情绪: {breadth['sentiment']}")
        log.info(f"  宽度评分: {breadth['breadth_score']:.0f}/100")

        # 轮动摘要
        summary = rotation_summary(df)
        log.info(f"\n🎯 轮动分析:")
        log.info(f"  {summary['headline']}")
        log.info(f"  轮动信号: {summary['rotation_signal']}")

        if summary["top_sectors"]:
            log.info(f"\n  强势板块 Top 5:")
            for s in summary["top_sectors"]:
                log.info(f"    {s['name']}: {s['change_pct']:+.2f}% | 领涨: {s['leading']}")

        if summary["bottom_sectors"]:
            log.info(f"\n  弱势板块 Bottom 5:")
            for s in summary["bottom_sectors"]:
                log.info(f"    {s['name']}: {s['change_pct']:+.2f}% | 领涨: {s['leading']}")

        # 格式化表格
        table = format_sector_table(df, sort_by="change_pct", top_n=10)
        log.info(f"\n📋 涨幅榜 Top 10:\n{table.to_string()}")
    else:
        log.warning("获取板块数据失败")

    log.info("\n✅ 冒烟测试完成")
