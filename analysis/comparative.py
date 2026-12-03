"""多标的对比 + 相对强度（Relative Strength, RS）分析模块

借鉴 KairoTrend / TradingView 的 Multi-Compare 与 Mansfield RS 指标，
对一组 ETF 进行横向比较，找出「跑赢基准」的强势标的。

核心概念
--------
1. **RS 比值（Relative Strength）**
   RS = 标的价格 / 基准价格，归一化到起始日 = 1.0。
   - RS > 1：标的跑赢基准
   - RS < 1：标的跑输基准

2. **Mansfield RS**
   标准化的 RS，反映标的相对强度的趋势。
   - 0 为中性线（与基准同步）
   - >0 为相对强势，<0 为相对弱势
   - 趋势向上代表相对强度在改善

3. **归一化曲线**
   各标的起始价格 = 1.0，便于横向比较累计涨跌幅。

4. **多周期收益矩阵**
   各标的在 1周/1月/3月/6月/YTD/1年 区间的收益率，做热力图着色。

主要接口
--------
- :func:`relative_strength`        单标的 RS 序列
- :func:`mansfield_rs`             Mansfield RS 序列
- :func:`multi_compare`            多标的归一化对比
- :func:`returns_matrix`           多周期收益矩阵
- :func:`compare_summary`          一句话汇总（找最强/最弱）
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 单标的相对强度
# =========================================================================
def relative_strength(df: pd.DataFrame,
                      benchmark: pd.DataFrame,
                      col: str = "close") -> pd.Series:
    """计算标的相对基准的 RS 比值序列（归一化到起始日 = 1.0）

    Parameters
    ----------
    df : DataFrame
        标的 K 线，需含 ``date`` 和 ``col`` 列。
    benchmark : DataFrame
        基准 K 线，结构同 ``df``。
    col : str, default "close"
        用于比较的价格列。

    Returns
    -------
    pandas.Series
        RS 序列，索引与 df 对齐。基准列对齐失败时返回全 1.0。
    """
    if df is None or df.empty or benchmark is None or benchmark.empty:
        return pd.Series(1.0, index=df.index if df is not None else None)

    # 按日期对齐
    merged = pd.merge(
        df[["date", col]].rename(columns={col: "price"}),
        benchmark[["date", col]].rename(columns={col: "bench"}),
        on="date",
        how="inner",
    )
    if merged.empty:
        return pd.Series(1.0, index=df.index)

    # 归一化到首日 = 1.0
    ratio = merged["price"] / merged["bench"]
    rs = ratio / ratio.iloc[0]

    # 重新映射回原 df 索引（长度可能不一致，按日期对齐）
    out = pd.Series(np.nan, index=df.index)
    out.loc[merged.index] = rs.values
    # 前向填充无对应的日期
    out = out.ffill().bfill().fillna(1.0)
    return out


def mansfield_rs(df: pd.DataFrame,
                 benchmark: pd.DataFrame,
                 period: int = 52,
                 col: str = "close") -> pd.Series:
    """计算 Mansfield RS 指标

    公式：
        RS_raw = price / benchmark          （原始 RS 比值）
        RS_ma  = RS_raw.rolling(period).mean()
        MRS    = (RS_raw / RS_ma - 1) * 100

    解释：
        - >0：标的相对强度高于过去 period 日均值 → 相对强势
        - <0：低于均值 → 相对弱势
        - 趋势向上代表相对强度在改善

    Parameters
    ----------
    df, benchmark : DataFrame
        标的与基准 K 线。
    period : int, default 52
        平滑窗口（日线默认 52 ≈ 2.5 个月，借鉴 Mansfield 原始周线设定）。
    col : str, default "close"

    Returns
    -------
    pandas.Series
        Mansfield RS 序列，与 df 对齐。
    """
    rs_raw = relative_strength(df, benchmark, col=col)
    rs_ma = rs_raw.rolling(window=period, min_periods=max(period // 4, 5)).mean()
    mrs = (rs_raw / rs_ma - 1.0) * 100.0
    return mrs.fillna(0.0)


# =========================================================================
# 2. 多标的对比
# =========================================================================
def multi_compare(dfs: Dict[str, pd.DataFrame],
                  col: str = "close",
                  benchmark_code: Optional[str] = None) -> pd.DataFrame:
    """多标的归一化收益曲线（起始日 = 1.0）

    所有标的统一归一化到「公共起始日」（所有标的都有数据的第一个交易日），
    确保横向比较公平——避免某标的数据较短时被错误归一化到不同起点。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{代码: K线 DataFrame}`` 字典。
    col : str, default "close"
        比较价格列。
    benchmark_code : str, optional
        基准代码（必须在 dfs 中）。若指定，会单独输出一列 RS（相对基准）。

    Returns
    -------
    pandas.DataFrame
        列：``date`` + 每个代码的归一化净值 + （可选）每个代码的 RS 列。
    """
    if not dfs:
        return pd.DataFrame()

    # 1) 构建完整日期轴（所有标的日期的并集）
    all_dates: List[pd.Timestamp] = []
    for c, d in dfs.items():
        if d is not None and not d.empty:
            all_dates.extend(pd.to_datetime(d["date"]).tolist())
    if not all_dates:
        return pd.DataFrame()

    date_index = pd.DatetimeIndex(sorted(set(all_dates)))
    out = pd.DataFrame({"date": date_index})

    # 2) 把每个标的对齐到完整日期轴
    aligned_series: Dict[str, pd.Series] = {}
    for code, d in dfs.items():
        if d is None or d.empty:
            continue
        tmp = d[["date", col]].copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp = tmp.set_index("date")[col]
        aligned_series[code] = tmp.reindex(date_index).ffill()

    if not aligned_series:
        return out

    # 3) 找公共起始日：所有标的首个非 NaN 的日期的最大值
    #    （即所有标的都有数据的最早日期）
    first_dates = []
    for code, s in aligned_series.items():
        fv = s.first_valid_index()
        if fv is not None:
            first_dates.append(fv)
    if not first_dates:
        return out
    common_start = max(first_dates)  # 取最晚的，保证所有标的都有数据

    # 4) 从公共起始日开始归一化
    #    截取从 common_start 开始的数据
    mask = out["date"] >= common_start
    out = out[mask].reset_index(drop=True)

    # 重新对齐 series 到截取后的日期
    trimmed_index = out["date"]
    bench_norm_series = None
    if benchmark_code and benchmark_code in aligned_series:
        bench_full = aligned_series[benchmark_code]
        # 基准在 common_start 的值
        bench_start_val = bench_full.loc[common_start]
        if pd.notna(bench_start_val) and bench_start_val > 0:
            bench_norm_series = bench_full.reindex(trimmed_index) / bench_start_val

    for code, s in aligned_series.items():
        start_val = s.loc[common_start]
        if pd.isna(start_val) or start_val <= 0:
            out[code] = np.nan
            continue
        norm = s.reindex(trimmed_index) / start_val
        out[code] = norm.values

        # 若有基准且当前标的不等于基准，计算 RS = 标的归一化 / 基准归一化
        if bench_norm_series is not None and code != benchmark_code:
            rs = norm / bench_norm_series.replace(0, np.nan)
            out[f"{code}_RS"] = rs.values

    return out


def returns_matrix(dfs: Dict[str, pd.DataFrame],
                   col: str = "close",
                   periods: Optional[List[Tuple[str, int]]] = None) -> pd.DataFrame:
    """多标的 × 多周期收益率矩阵

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{代码: K线}``。
    col : str, default "close"
    periods : list of (label, days), optional
        默认：1周(5)/1月(21)/3月(63)/6月(126)/1年(252)/YTD。

    Returns
    -------
    pandas.DataFrame
        行=代码，列=周期标签，值=收益率（小数）。
    """
    if periods is None:
        # YTD 单独处理
        periods = [("1周", 5), ("1月", 21), ("3月", 63), ("6月", 126), ("1年", 252)]

    rows = []
    for code, d in dfs.items():
        if d is None or d.empty or col not in d.columns:
            continue
        s = d[col].dropna().reset_index(drop=True)
        if len(s) < 2:
            continue
        row: Dict[str, Any] = {"code": code}
        last = s.iloc[-1]
        for label, n in periods:
            if len(s) > n:
                past = s.iloc[-1 - n]
                row[label] = (last / past - 1.0) if past > 0 else np.nan
            else:
                row[label] = np.nan
        # YTD：今年第一个交易日
        if "date" in d.columns:
            d2 = d.copy()
            d2["date"] = pd.to_datetime(d2["date"])
            this_year = d2[d2["date"].dt.year == d2["date"].iloc[-1].year]
            if not this_year.empty and len(this_year) > 1:
                ytd_start = this_year[col].iloc[0]
                if ytd_start > 0:
                    row["YTD"] = last / ytd_start - 1.0
                else:
                    row["YTD"] = np.nan
            else:
                row["YTD"] = np.nan
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("code")


# =========================================================================
# 3. 汇总：一句话总结 + 强弱排名
# =========================================================================
def compare_summary(multi_df: pd.DataFrame,
                    returns_df: pd.DataFrame,
                    benchmark_code: Optional[str] = None) -> Dict[str, Any]:
    """生成对比汇总

    Parameters
    ----------
    multi_df : DataFrame
        :func:`multi_compare` 的输出（含归一化净值 + 可选 RS 列）。
    returns_df : DataFrame
        :func:`returns_matrix` 的输出。
    benchmark_code : str, optional
        基准代码。

    Returns
    -------
    dict
        - ``latest_returns`` : 各标的全区间累计收益（降序）
        - ``strongest`` : 最强标的 {code, ret}
        - ``weakest`` : 最弱标的 {code, ret}
        - ``rs_ranking`` : RS 排名（仅当有基准时）
        - ``summary`` : 一句话总结
    """
    # 区间累计收益：取最后一行净值 - 1
    nav_cols = [c for c in multi_df.columns
                if c != "date" and not c.endswith("_RS")]
    latest = multi_df[nav_cols].iloc[-1] if not multi_df.empty else pd.Series(dtype=float)

    rets = (latest - 1.0).dropna()
    rets = rets.sort_values(ascending=False)

    result: Dict[str, Any] = {
        "latest_returns": rets.to_dict(),
        "strongest": {"code": rets.index[0], "ret": float(rets.iloc[0])} if len(rets) else None,
        "weakest": {"code": rets.index[-1], "ret": float(rets.iloc[-1])} if len(rets) else None,
    }

    # RS 排名（若有 RS 列）
    rs_cols = [c for c in multi_df.columns if c.endswith("_RS")]
    if rs_cols:
        rs_latest = multi_df[rs_cols].iloc[-1].dropna()
        # 去掉 _RS 后缀，还原代码
        rs_latest.index = [c.replace("_RS", "") for c in rs_latest.index]
        rs_latest = rs_latest.sort_values(ascending=False)
        result["rs_ranking"] = rs_latest.to_dict()
        result["rs_strongest"] = (
            {"code": rs_latest.index[0], "rs": float(rs_latest.iloc[0])}
            if len(rs_latest) else None
        )
        result["rs_weakest"] = (
            {"code": rs_latest.index[-1], "rs": float(rs_latest.iloc[-1])}
            if len(rs_latest) else None
        )

    # 一句话总结（注意：负数不要再加前导 +，避免 +-20.4% 这种显示）
    parts = []
    if result.get("strongest"):
        s = result["strongest"]
        parts.append(f"最强 {s['code']}（{s['ret']:+.1%}）")
    if result.get("weakest") and (not result.get("strongest")
                                   or result["weakest"]["code"] != result["strongest"]["code"]):
        w = result["weakest"]
        parts.append(f"最弱 {w['code']}（{w['ret']:+.1%}）")
    if result.get("rs_strongest") and benchmark_code:
        r = result["rs_strongest"]
        # 只在非基准标的时才显示「相对基准」评价
        if r["code"] != benchmark_code:
            if r["rs"] > 1.001:
                parts.append(f"相对 {benchmark_code} 最强 {r['code']}（RS {r['rs']:.2f}，跑赢基准）")
            elif r["rs"] < 0.999:
                # RS < 1 说明最强的标的也跑输基准
                parts.append(f"全部标的均跑输 {benchmark_code}（最接近的是 {r['code']}，RS {r['rs']:.2f}）")
            else:
                # RS ≈ 1 说明与基准基本持平
                parts.append(f"{r['code']} 与 {benchmark_code} 基本持平（RS {r['rs']:.2f}）")
    result["summary"] = " · ".join(parts) if parts else "数据不足"

    return result


# =========================================================================
# 4. RS 动量：RS 在一段时间内的变化率
#    用于判断「相对强度正在改善」还是「正在恶化」
# =========================================================================
def rs_momentum(dfs: Dict[str, pd.DataFrame],
                benchmark: pd.DataFrame,
                periods: Optional[List[Tuple[str, int]]] = None,
                col: str = "close") -> pd.DataFrame:
    """计算每个标的相对基准的 RS 动量（RS 在过去 N 日的变化率）

    定义：RS_mom_N = RS今日 / RS_(今日-N) - 1
    - RS_mom > 0：相对强度在改善（正在变强）
    - RS_mom < 0：相对强度在恶化（正在变弱）

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        所有标的的 K 线。
    benchmark : DataFrame
        基准 K 线。
    periods : list of (label, days), optional
        动量窗口，默认 [(30日, 30), (90日, 90)]。
    col : str, default "close"

    Returns
    -------
    pandas.DataFrame
        行=代码，列=动量周期标签，值=RS 变化率（小数）。
        按最新 RS 动量（首个周期）降序返回。
    """
    if periods is None:
        periods = [("30日", 30), ("90日", 90)]
    if benchmark is None or benchmark.empty:
        return pd.DataFrame()

    rows = []
    for code, d in dfs.items():
        if d is None or d.empty or code is None:
            continue
        # 计算该标的相对基准的 RS 序列（归一化后）
        rs = relative_strength(d, benchmark, col=col)
        row: Dict[str, Any] = {"code": code}
        for label, n in periods:
            if len(rs) > n and rs.iloc[-1 - n] > 0:
                past = rs.iloc[-1 - n]
                cur = rs.iloc[-1]
                row[label] = cur / past - 1.0
            else:
                row[label] = np.nan
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("code")
    # 按首个动量周期降序
    if df.shape[1] > 0:
        df = df.sort_values(df.columns[0], ascending=False)
    return df


# =========================================================================
# 5. 风险/收益散点图数据
#    横轴 = 年化波动率，纵轴 = 累计收益率，气泡大小 = 日均成交额
# =========================================================================
def risk_return_scatter(dfs: Dict[str, pd.DataFrame],
                        col: str = "close",
                        annualization: int = 252) -> pd.DataFrame:
    """计算每个标的的风险（年化波动率）和收益（累计收益）

    公式：
    - 日收益率 = close.pct_change()
    - 年化波动率 = 日收益率.std() * sqrt(252)
    - 累计收益 = close.iloc[-1] / close.iloc[0] - 1
    - 最大回撤 = (cummax - close) / cummax 的最大值

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        各标的 K 线。
    col : str, default "close"
        价格列。
    annualization : int, default 252
        年化因子（日线 = 252）。

    Returns
    -------
    pandas.DataFrame
        行=代码，列=[volatility, return, max_drawdown, sharpe]。
    """
    rows = []
    for code, d in dfs.items():
        if d is None or d.empty or col not in d.columns:
            continue
        s = d[col].dropna()
        if len(s) < 2:
            continue
        # 日收益率
        rets = s.pct_change().dropna()
        # 年化波动率
        vol = float(rets.std() * np.sqrt(annualization)) if len(rets) > 0 else np.nan
        # 累计收益
        total_ret = float(s.iloc[-1] / s.iloc[0] - 1.0) if s.iloc[0] > 0 else np.nan
        # 最大回撤
        cummax = s.cummax()
        drawdown = (s - cummax) / cummax
        mdd = float(drawdown.min())  # 负数
        # 夏普比率（无风险利率取 0）
        sharpe = float(rets.mean() / rets.std() * np.sqrt(annualization)) if rets.std() > 0 else np.nan

        rows.append({
            "code": code,
            "volatility": vol,
            "return": total_ret,
            "max_drawdown": mdd,
            "sharpe": sharpe,
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("code")


# =========================================================================
# 6. 相关性矩阵：标的间日收益率的相关系数
# =========================================================================
def correlation_matrix(dfs: Dict[str, pd.DataFrame],
                       col: str = "close",
                       method: str = "pearson") -> pd.DataFrame:
    """计算标的间收益率的相关系数矩阵

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        各标的 K 线。
    col : str, default "close"
    method : str, default "pearson"
        相关系数计算方法：pearson / spearman / kendall。

    Returns
    -------
    pandas.DataFrame
        方阵，行/列都是标的代码，值=相关系数（-1 ~ 1）。
    """
    # 把每个标的的日收益率对齐到公共日期轴
    rets_dict: Dict[str, pd.Series] = {}
    for code, d in dfs.items():
        if d is None or d.empty or col not in d.columns:
            continue
        tmp = d[["date", col]].copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp = tmp.set_index("date")[col]
        rets_dict[code] = tmp.pct_change()

    if len(rets_dict) < 2:
        return pd.DataFrame()

    # 按日期对齐
    df_all = pd.DataFrame(rets_dict)
    # 计算相关系数
    corr = df_all.corr(method=method)
    return corr


# =========================================================================
# 7. 全标的 RS 趋势矩阵：每个标的相对基准的 RS 时间序列
#    用于热力图展示「群体相对强弱」随时间的变化
# =========================================================================
def rs_trend_matrix(dfs: Dict[str, pd.DataFrame],
                    benchmark: pd.DataFrame,
                    col: str = "close",
                    resample_freq: Optional[str] = "W") -> pd.DataFrame:
    """计算所有标的相对基准的 RS 趋势矩阵

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        各标的 K 线。
    benchmark : DataFrame
        基准 K 线。
    col : str, default "close"
    resample_freq : str, optional
        重采样频率以降低数据量，默认 'W'（周线）。
        传 None 表示不重采样（保留日线）。

    Returns
    -------
    pandas.DataFrame
        行=日期（重采样后），列=标的代码，值=RS 比值（归一化到首日=1.0）。
        基准列不包含在内。
    """
    if benchmark is None or benchmark.empty:
        return pd.DataFrame()

    # 基准价格序列
    bench = benchmark[["date", col]].copy()
    bench["date"] = pd.to_datetime(bench["date"])
    bench = bench.set_index("date")[col]

    # 收集每个标的的 RS 序列
    rs_dict: Dict[str, pd.Series] = {}
    for code, d in dfs.items():
        if d is None or d.empty or col not in d.columns:
            continue
        tmp = d[["date", col]].copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp = tmp.set_index("date")[col]
        # 按日期对齐标的和基准
        merged = pd.concat([tmp.rename("p"), bench.rename("b")], axis=1).dropna()
        if merged.empty or len(merged) < 2:
            continue
        # 归一化 RS = 标的 / 基准，再除以首日
        ratio = merged["p"] / merged["b"]
        rs = ratio / ratio.iloc[0]
        rs_dict[code] = rs

    if not rs_dict:
        return pd.DataFrame()

    # 合并为 DataFrame
    out = pd.DataFrame(rs_dict)
    out = out.sort_index()

    # 重采样以降低热力图数据量
    if resample_freq:
        try:
            # 取每周最后一个值
            out = out.resample(resample_freq).last().dropna(how="all")
        except Exception as e:
            logger.warning(f"RS 趋势重采样失败: {e}")

    return out


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("comp_test")

    np.random.seed(42)
    n = 300
    dates = pd.date_range("2024-01-01", periods=n)

    def _make(seed: int, drift: float):
        px = pd.DataFrame({
            "date": dates,
            "close": np.cumprod(1 + np.random.randn(n) * 0.01 + drift) * 10,
        })
        return px

    bench = _make(0, 0.0005)
    a = _make(1, 0.0012)   # 跑赢
    b = _make(2, 0.0003)   # 接近基准
    c = _make(3, -0.0002)  # 跑输

    dfs = {"510300": bench, "A": a, "B": b, "C": c}

    multi = multi_compare(dfs, benchmark_code="510300")
    log.info(f"multi_compare 列: {list(multi.columns)}")
    log.info(f"最后一行:\n{multi.iloc[-1]}")

    rets = returns_matrix(dfs)
    log.info(f"收益矩阵:\n{rets}")

    rs = mansfield_rs(a, bench)
    log.info(f"Mansfield RS 最新: {rs.iloc[-1]:.2f}")

    summ = compare_summary(multi, rets, benchmark_code="510300")
    log.info(f"汇总: {summ}")

    # ---- 新增函数冒烟测试 ----
    # RS 动量
    mom = rs_momentum(dfs, bench)
    log.info(f"RS 动量:\n{mom}")

    # 风险/收益散点
    rr = risk_return_scatter(dfs)
    log.info(f"风险/收益:\n{rr}")

    # 相关性矩阵
    corr = correlation_matrix(dfs)
    log.info(f"相关性矩阵 shape: {corr.shape}")

    # RS 趋势矩阵
    rstm = rs_trend_matrix(dfs, bench, resample_freq="W")
    log.info(f"RS 趋势矩阵 shape: {rstm.shape}")

    log.info("=== comparative.py 冒烟测试通过 ===")
