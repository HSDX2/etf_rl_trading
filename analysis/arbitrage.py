"""ETF 折溢价监控 & 套利机会分析模块

ETF 套利核心逻辑：
- **溢价套利**（市价 > 净值）：买入一篮子股票 → 申购 ETF → 卖出 ETF
- **折价套利**（市价 < 净值）：买入 ETF → 赎回 ETF → 卖出一篮子股票

但对于个人投资者，通常只能通过二级市场买卖 ETF 实现折价套利。
本模块重点计算「安全折价率」，即扣除所有成本后的真实套利收益。

数据来源：Akshare fund_etf_spot_em（东方财富 ETF 实时行情）

主要接口
--------
- :func:`fetch_etf_premium`     获取单只 ETF 折溢价数据
- :func:`fetch_etf_pool_premium` 获取 ETF 池折溢价排行榜
- :func:`estimate_arbitrage`    估算套利收益
- :func:`arbitrage_summary`     汇总统计
"""

from __future__ import annotations

from datetime import datetime
import time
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
# 0. 模块级实时行情缓存
# 性能优化：fetch_etf_premium 原本对每只 ETF 都调用一次
# ak.fund_etf_spot_em()（全表抓取），15 只就要抓 15 次网络请求。
# 改为在 cache_ttl 窗口内只抓取一次全表，再在内存中按代码筛选。
# =========================================================================
_SPOT_CACHE: Dict[str, Any] = {"ts": 0.0, "df": None}  # 东方财富 ETF 全表缓存


def _fetch_spot_table(cache_ttl: int = 30) -> Optional[pd.DataFrame]:
    """带模块级缓存的东方财富 ETF 实时行情全表抓取

    Parameters
    ----------
    cache_ttl : int, default 30
        缓存有效期（秒）。窗口内命中缓存则不再发起网络请求。

    Returns
    -------
    pandas.DataFrame 或 None
        ETF 实时行情全表；抓取失败返回 None。
    """
    global _SPOT_CACHE
    now = time.time()
    # 命中缓存：直接返回（避免同一 rerun 内多次全表抓取）
    if _SPOT_CACHE["df"] is not None and now - _SPOT_CACHE["ts"] < cache_ttl:
        return _SPOT_CACHE["df"]
    # 未命中：抓取全表并写入缓存（缓存时间从抓取时刻起算）
    try:
        df = ak.fund_etf_spot_em()
        if df is not None and not df.empty:
            _SPOT_CACHE = {"ts": now, "df": df}
            return df
        return _SPOT_CACHE["df"] if _SPOT_CACHE["df"] is not None else None
    except Exception as e:
        logger.warning(f"抓取东方财富 ETF 全表失败: {e}")
        # 网络失败时退回旧缓存，保证页面可用
        return _SPOT_CACHE["df"] if _SPOT_CACHE["df"] is not None else None


# =========================================================================
# 1. 折溢价数据获取
# =========================================================================
def fetch_etf_premium(code: str, cache_ttl: int = 30) -> Dict[str, Any]:
    """获取单只 ETF 的实时折溢价数据

    Parameters
    ----------
    code : str
        ETF 代码，例如 "510300"。
    cache_ttl : int, default 30
        本地缓存有效期（秒）。

    Returns
    -------
    dict
        - ``code``: ETF 代码
        - ``name``: ETF 名称
        - ``price``: 市价（最新价）
        - ``nav``: 净值（IOPV 实时估值）
        - ``premium_rate``: 折溢价率（正数=溢价，负数=折价）
        - ``change``: 涨跌额
        - ``change_pct``: 涨跌幅
        - ``volume``: 成交量
        - ``amount``: 成交额
        - ``timestamp``: 数据时间
        - ``is_valid``: 数据是否有效
    """
    if not _HAS_AKSHARE:
        return _empty_premium_result(code, "Akshare 未安装")

    try:
        df = _fetch_spot_table(cache_ttl=cache_ttl)
        if df is None or df.empty:
            return _empty_premium_result(code, "接口返回空数据")

        # 查找目标 ETF
        code_str = str(code).strip()
        code_col = "代码" if "代码" in df.columns else df.columns[0]
        df[code_col] = df[code_col].astype(str)
        row = df[df[code_col] == code_str]

        if row.empty:
            return _empty_premium_result(code, f"未找到 ETF {code}")

        r = row.iloc[0]

        price = float(r.get("最新价", 0) or 0)
        nav = float(r.get("IOPV实时估值", 0) or 0)
        premium = float(r.get("基金折价率", 0) or 0) / 100.0  # 转换为小数

        # 如果接口返回的折价率为空，手动计算
        if premium == 0 and price > 0 and nav > 0:
            premium = (price / nav - 1.0)

        return {
            "code": code_str,
            "name": str(r.get("名称", "")),
            "price": price,
            "nav": nav,
            "premium_rate": premium,
            "premium_pct": premium * 100,  # 百分比形式
            "change": float(r.get("涨跌额", 0) or 0),
            "change_pct": float(r.get("涨跌幅", 0) or 0),
            "volume": float(r.get("成交量", 0) or 0),
            "amount": float(r.get("成交额", 0) or 0),
            "turnover_rate": float(r.get("换手率", 0) or 0),
            "market_cap": float(r.get("总市值", 0) or 0),
            "timestamp": str(r.get("更新时间", "")),
            "data_date": str(r.get("数据日期", "")),
            "is_valid": price > 0 and nav > 0,
        }
    except Exception as e:
        logger.warning(f"获取 ETF {code} 折溢价数据失败: {e}")
        return _empty_premium_result(code, str(e))


def fetch_etf_pool_premium(
    codes: List[str],
    cache_ttl: int = 30,
) -> pd.DataFrame:
    """获取 ETF 池中所有标的的折溢价数据

    Parameters
    ----------
    codes : list[str]
        ETF 代码列表。
    cache_ttl : int
        缓存有效期（秒）。

    Returns
    -------
    pandas.DataFrame
        按溢价率降序排列的折溢价数据表。
    """
    rows = []
    for code in codes:
        data = fetch_etf_premium(code, cache_ttl=cache_ttl)
        if data.get("is_valid"):
            rows.append(data)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # 按溢价率降序（溢价最高的在前）
    df = df.sort_values("premium_rate", ascending=False)
    df = df.reset_index(drop=True)
    return df


def _empty_premium_result(code: str, reason: str = "") -> Dict[str, Any]:
    """空折溢价结果"""
    return {
        "code": code,
        "name": "",
        "price": 0.0,
        "nav": 0.0,
        "premium_rate": 0.0,
        "premium_pct": 0.0,
        "change": 0.0,
        "change_pct": 0.0,
        "volume": 0.0,
        "amount": 0.0,
        "turnover_rate": 0.0,
        "market_cap": 0.0,
        "timestamp": "",
        "data_date": "",
        "is_valid": False,
        "error": reason,
    }


# =========================================================================
# 2. 套利收益估算
# =========================================================================
def estimate_arbitrage(
    premium_data: Dict[str, Any],
    trade_amount: float = 100_000.0,
    commission_rate: float = 0.0003,
    stamp_tax_rate: float = 0.0005,
    impact_cost: float = 0.001,
) -> Dict[str, Any]:
    """估算 ETF 套利收益

    套利场景：
    - **折价套利**（premium_rate < 0）：
      买入 ETF → 赎回 ETF → 卖出一篮子股票
      适用于持有底仓的投资者（T+0 卖出）

    - **溢价套利**（premium_rate > 0）：
      买入一篮子股票 → 申购 ETF → 卖出 ETF
      适用于能做 T+0 的投资者（通常需底仓）

    成本构成：
    - 佣金：买卖双边各 0.03%
    - 印花税：卖出股票 0.05%
    - 冲击成本：0.1%（流动性溢价/折价）

    Parameters
    ----------
    premium_data : dict
        :func:`fetch_etf_premium` 的输出。
    trade_amount : float, default 100000
        拟交易金额（元）。
    commission_rate : float, default 0.0003
        佣金率（单边）。
    stamp_tax_rate : float, default 0.0005
        印花税率（仅卖出收取）。
    impact_cost : float, default 0.001
        冲击成本（流动性影响）。

    Returns
    -------
    dict
        - ``direction``: 套利方向（"折价套利" / "溢价套利" / "无机会"）
        - ``gross_profit``: 毛利润
        - ``total_cost``: 总成本
        - ``net_profit``: 净利润
        - ``net_profit_rate``: 净利率
        - ``is_available``: 是否可套利（扣除成本后仍有正收益）
        - ``break_even_premium``: 保本溢价率（扣除所有成本所需的最低溢价）
    """
    premium_rate = premium_data.get("premium_rate", 0)
    price = premium_data.get("price", 0)
    nav = premium_data.get("nav", 0)

    if price <= 0 or nav <= 0 or abs(premium_rate) < 0.001:
        return {
            "direction": "无机会",
            "gross_profit": 0.0,
            "total_cost": 0.0,
            "net_profit": 0.0,
            "net_profit_rate": 0.0,
            "is_available": False,
            "break_even_premium": 0.0,
            "reason": "折溢价率过低或数据无效",
        }

    # 计算成本
    # 买入 ETF 的成本
    buy_cost = trade_amount * commission_rate
    # 卖出 ETF 的成本（如果能做 T+0）
    sell_cost = trade_amount * commission_rate + trade_amount * stamp_tax_rate
    # 冲击成本
    impact = trade_amount * impact_cost

    # 总成本（单边套利）
    total_cost = buy_cost + impact  # 简化：假设已有底仓

    # 保本溢价率
    # 需要的溢价 = 成本率 = total_cost / trade_amount
    break_even_rate = total_cost / trade_amount

    if premium_rate < -break_even_rate:
        # 折价套利：市价 < 净值
        # 买入 ETF，赎回卖出股票
        direction = "折价套利"
        gross_profit = trade_amount * abs(premium_rate)
        net_profit = gross_profit - total_cost
    elif premium_rate > break_even_rate:
        # 溢价套利：市价 > 净值
        # 买入股票，申购 ETF，卖出 ETF
        direction = "溢价套利"
        gross_profit = trade_amount * abs(premium_rate)
        net_profit = gross_profit - total_cost
    else:
        return {
            "direction": "无机会",
            "gross_profit": 0.0,
            "total_cost": total_cost,
            "net_profit": 0.0,
            "net_profit_rate": 0.0,
            "is_available": False,
            "break_even_premium": break_even_rate,
            "reason": f"折溢价率 {premium_rate:.3%} 不足以覆盖成本 {break_even_rate:.3%}",
        }

    net_profit_rate = net_profit / trade_amount if trade_amount > 0 else 0

    return {
        "direction": direction,
        "gross_profit": gross_profit,
        "total_cost": total_cost,
        "net_profit": net_profit,
        "net_profit_rate": net_profit_rate,
        "is_available": net_profit > 0,
        "break_even_premium": break_even_rate,
    }


# =========================================================================
# 3. 汇总统计
# =========================================================================
def arbitrage_summary(
    premium_df: pd.DataFrame,
    trade_amount: float = 100_000.0,
) -> Dict[str, Any]:
    """折溢价汇总统计

    Parameters
    ----------
    premium_df : DataFrame
        :func:`fetch_etf_pool_premium` 的输出。
    trade_amount : float
        单笔交易金额（用于计算套利收益）。

    Returns
    -------
    dict
        - ``premium_count``: 溢价 ETF 数量
        - ``discount_count``: 折价 ETF 数量
        - ``highest_premium``: 最高溢价标的
        - ``deepest_discount``: 最大折价标的
        - ``arbitrage_opportunities``: 套利机会列表
        - ``headline``: 一句话摘要
    """
    if premium_df.empty:
        return {
            "premium_count": 0,
            "discount_count": 0,
            "highest_premium": None,
            "deepest_discount": None,
            "arbitrage_opportunities": [],
            "headline": "无有效折溢价数据",
        }

    premium_count = len(premium_df[premium_df["premium_rate"] > 0])
    discount_count = len(premium_df[premium_df["premium_rate"] < 0])

    # 最高溢价
    highest_premium = None
    if premium_count > 0:
        hp_row = premium_df[premium_df["premium_rate"] > 0].iloc[0]
        highest_premium = {
            "code": hp_row["code"],
            "name": hp_row["name"],
            "premium_pct": hp_row["premium_pct"],
            "price": hp_row["price"],
            "nav": hp_row["nav"],
        }

    # 最大折价
    deepest_discount = None
    if discount_count > 0:
        dd_df = premium_df[premium_df["premium_rate"] < 0]
        dd_row = dd_df.iloc[-1]  # 折价率最低的（最负）
        deepest_discount = {
            "code": dd_row["code"],
            "name": dd_row["name"],
            "premium_pct": dd_row["premium_pct"],
            "price": dd_row["price"],
            "nav": dd_row["nav"],
        }

    # 套利机会筛选
    opportunities = []
    for _, row in premium_df.iterrows():
        arb = estimate_arbitrage(
            {"premium_rate": row["premium_rate"], "price": row["price"], "nav": row["nav"]},
            trade_amount=trade_amount,
        )
        if arb["is_available"]:
            opportunities.append({
                "code": row["code"],
                "name": row["name"],
                "premium_pct": row["premium_pct"],
                "direction": arb["direction"],
                "net_profit": arb["net_profit"],
                "net_profit_rate": arb["net_profit_rate"],
            })

    # 一句话摘要
    parts = []
    parts.append(f"共 {len(premium_df)} 只 ETF")
    parts.append(f"溢价 {premium_count} 只")
    parts.append(f"折价 {discount_count} 只")

    if opportunities:
        parts.append(f"发现 {len(opportunities)} 个套利机会")
        best = max(opportunities, key=lambda x: x["net_profit"])
        parts.append(f"最佳: {best['code']} {best['direction']} 净利 {best['net_profit']:+.0f} 元")

    headline = " · ".join(parts)

    return {
        "premium_count": premium_count,
        "discount_count": discount_count,
        "highest_premium": highest_premium,
        "deepest_discount": deepest_discount,
        "arbitrage_opportunities": opportunities,
        "headline": headline,
    }


# =========================================================================
# 4. 格式化输出
# =========================================================================
def format_premium_table(premium_df: pd.DataFrame) -> pd.DataFrame:
    """格式化折溢价数据表（用于 Dashboard 展示）

    Parameters
    ----------
    premium_df : DataFrame
        :func:`fetch_etf_pool_premium` 的输出。

    Returns
    -------
    pandas.DataFrame
        格式化后的展示用表格。
    """
    if premium_df.empty:
        return pd.DataFrame()

    display = premium_df.copy()
    display["代码"] = display["code"]
    display["名称"] = display["name"]
    display["市价"] = display["price"].apply(lambda x: f"{x:.3f}")
    display["净值"] = display["nav"].apply(lambda x: f"{x:.3f}")
    display["折溢价率"] = display["premium_pct"].apply(lambda x: f"{x:+.2f}%")
    display["涨跌额"] = display["change"].apply(lambda x: f"{x:+.3f}")
    display["涨跌幅"] = display["change_pct"].apply(lambda x: f"{x:+.2f}%")
    display["成交额(万)"] = (display["amount"] / 10000).apply(lambda x: f"{x:,.0f}")
    display["换手率"] = display["turnover_rate"].apply(lambda x: f"{x:.2f}%")

    return display[["代码", "名称", "市价", "净值", "折溢价率", "涨跌额", "涨跌幅", "成交额(万)", "换手率"]]


# =========================================================================
# 5. 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("arbitrage_test")

    test_codes = ["510300", "159915", "512880", "510500", "588000"]

    log.info("=== ETF 折溢价监控 冒烟测试 ===")
    log.info(f"测试标的: {test_codes}")

    # 获取折溢价数据
    premium_df = fetch_etf_pool_premium(test_codes)

    if not premium_df.empty:
        log.info(f"获取成功 {len(premium_df)} 只 ETF:")
        for _, row in premium_df.iterrows():
            log.info(
                f"  {row['code']} {row['name']}: "
                f"市价 {row['price']:.3f} | "
                f"净值 {row['nav']:.3f} | "
                f"折溢价 {row['premium_pct']:+.2f}%"
            )

        # 汇总
        summary = arbitrage_summary(premium_df, trade_amount=100_000)
        log.info(f"\n汇总: {summary['headline']}")
        log.info(f"溢价 {summary['premium_count']} 只, 折价 {summary['discount_count']} 只")

        if summary["arbitrage_opportunities"]:
            log.info("\n套利机会:")
            for opp in summary["arbitrage_opportunities"]:
                log.info(
                    f"  {opp['code']} {opp['direction']}: "
                    f"折溢价 {opp['premium_pct']:+.2f}% | "
                    f"净利 {opp['net_profit']:+.0f} 元 ({opp['net_profit_rate']:+.3%})"
                )

        # 格式化表格
        display_table = format_premium_table(premium_df)
        log.info(f"\n展示表格:\n{display_table}")
    else:
        log.warning("获取折溢价数据失败，可能非交易时间或数据源限流")

    log.info("✅ 冒烟测试完成")
