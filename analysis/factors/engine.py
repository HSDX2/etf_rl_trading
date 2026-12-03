"""因子批量计算引擎

提供统一的因子计算入口，支持单因子、多因子、截面、面板等多种计算模式，
封装因子注册表的查询和实例化逻辑，对外暴露简洁接口。

设计要点
--------
1. **单因子计算**：按因子代码计算单个因子序列。
2. **多因子计算**：批量计算多个因子，返回 DataFrame。
3. **截面计算**：对多只 ETF 在指定日期计算因子值，返回截面矩阵。
4. **面板计算**：对多只 ETF 计算完整因子面板，返回 {code: factor_df}。
5. **可选数据提供者**：支持传入 ETFDataProvider，自动拉取数据。
"""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)

# 直接运行本文件时，将项目根目录加入 sys.path，保证绝对导入可用
if __package__ in (None, ""):
    import os
    import sys
    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

try:
    from .factor_base import FactorBase, FactorRegistry
except ImportError:  # 直接运行本文件时退化为绝对导入
    from analysis.factors.factor_base import FactorBase, FactorRegistry


# =========================================================================
# 因子计算引擎
# =========================================================================
class FactorEngine:
    """因子批量计算引擎

    Parameters
    ----------
    provider : ETFDataProvider, optional
        数据提供者。传入后可通过 ETF 代码直接拉取数据并计算因子。
    """

    def __init__(self, provider=None):
        self.provider = provider
        # 因子实例缓存（避免重复实例化）
        self._factor_cache: Dict[str, FactorBase] = {}

    # ---------------------------------------------------------------------
    # 内部辅助
    # ---------------------------------------------------------------------
    def _get_factor(self, code: str) -> FactorBase:
        """获取因子实例（带缓存）

        Parameters
        ----------
        code : str
            因子代码。

        Returns
        -------
        FactorBase
            因子实例。
        """
        if code not in self._factor_cache:
            self._factor_cache[code] = FactorRegistry.create(code)
        return self._factor_cache[code]

    def _get_df(self, df_or_code, **kwargs) -> pd.DataFrame:
        """获取 DataFrame：支持直接传入 df 或 ETF 代码

        Parameters
        ----------
        df_or_code : DataFrame or str
            行情数据 DataFrame 或 ETF 代码。
        **kwargs
            当传入 ETF 代码时，透传给 provider.get_history_data。

        Returns
        -------
        DataFrame
        """
        if isinstance(df_or_code, pd.DataFrame):
            return df_or_code
        if isinstance(df_or_code, str):
            if self.provider is None:
                raise ValueError(
                    "传入 ETF 代码时需要先配置 provider（FactorEngine(provider=...)）"
                )
            return self.provider.get_history_data(df_or_code, **kwargs)
        raise TypeError(f"不支持的输入类型: {type(df_or_code)}")

    # ---------------------------------------------------------------------
    # 1. 单因子计算
    # ---------------------------------------------------------------------
    def compute_factor(self,
                       df: pd.DataFrame,
                       factor_code: str,
                       **kwargs) -> pd.Series:
        """计算单个因子

        Parameters
        ----------
        df : DataFrame
            行情数据。
        factor_code : str
            因子代码。
        **kwargs
            透传给因子的 compute 方法（如 period、ma_period 等）。

        Returns
        -------
        pd.Series
            因子值序列。
        """
        factor = self._get_factor(factor_code)
        return factor.compute(df, **kwargs)

    # ---------------------------------------------------------------------
    # 2. 多因子计算
    # ---------------------------------------------------------------------
    def compute_factors(self,
                        df: pd.DataFrame,
                        factor_codes: List[str],
                        **kwargs) -> pd.DataFrame:
        """计算多个因子，返回 DataFrame

        Parameters
        ----------
        df : DataFrame
            行情数据。
        factor_codes : list[str]
            因子代码列表。
        **kwargs
            透传给每个因子的 compute 方法（按因子代码区分时请使用
            字典形式，如 ``ret_n__period=10`` 暂不支持，统一参数）。

        Returns
        -------
        DataFrame
            列名为因子代码，与 df 等长。
        """
        if not factor_codes:
            return pd.DataFrame(index=df.index if df is not None else [])

        factor_dict: Dict[str, pd.Series] = {}
        for code in factor_codes:
            try:
                series = self.compute_factor(df, code, **kwargs)
                factor_dict[code] = series
            except Exception as e:
                logger.error(f"计算因子 {code} 失败: {e}")
                factor_dict[code] = pd.Series(np.nan, index=df.index, name=code)

        return pd.DataFrame(factor_dict)

    # ---------------------------------------------------------------------
    # 3. 截面因子计算
    # ---------------------------------------------------------------------
    def compute_cross_section(self,
                              dfs: Dict[str, pd.DataFrame],
                              factor_codes: List[str],
                              date: Optional[str] = None,
                              **kwargs) -> pd.DataFrame:
        """计算截面因子值

        对多只 ETF 在指定日期（默认最新日期）计算因子值，
        返回以 ETF 代码为行、因子代码为列的截面矩阵。

        Parameters
        ----------
        dfs : dict[str, DataFrame]
            ``{etf_code: df}`` 字典，每只 ETF 的行情数据。
        factor_codes : list[str]
            因子代码列表。
        date : str, optional
            目标日期（YYYY-MM-DD）。None 时取每只 ETF 的最新值。
        **kwargs
            透传给因子计算。

        Returns
        -------
        DataFrame
            index = ETF 代码，columns = 因子代码。
        """
        if not dfs or not factor_codes:
            return pd.DataFrame()

        rows = {}
        for etf_code, df in dfs.items():
            try:
                factor_df = self.compute_factors(df, factor_codes, **kwargs)
                if factor_df.empty:
                    rows[etf_code] = {code: np.nan for code in factor_codes}
                    continue

                if date is not None:
                    # 按日期筛选
                    if "date" in df.columns:
                        date_mask = pd.to_datetime(df["date"]) == pd.Timestamp(date)
                        if date_mask.any():
                            idx = date_mask.idxmax() if hasattr(date_mask, "idxmax") else None
                            if idx is not None:
                                row = factor_df.loc[idx].to_dict()
                            else:
                                row = {code: np.nan for code in factor_codes}
                        else:
                            row = {code: np.nan for code in factor_codes}
                    else:
                        # 没有 date 列时，取最后一行
                        row = factor_df.iloc[-1].to_dict()
                else:
                    # 取最新有效值
                    row = {}
                    for code in factor_codes:
                        col = factor_df[code].dropna()
                        row[code] = float(col.iloc[-1]) if not col.empty else np.nan

                rows[etf_code] = row
            except Exception as e:
                logger.error(f"截面计算失败 etf={etf_code}: {e}")
                rows[etf_code] = {code: np.nan for code in factor_codes}

        return pd.DataFrame.from_dict(rows, orient="index")

    # ---------------------------------------------------------------------
    # 4. 面板数据计算
    # ---------------------------------------------------------------------
    def compute_panel(self,
                      dfs: Dict[str, pd.DataFrame],
                      factor_codes: List[str],
                      **kwargs) -> Dict[str, pd.DataFrame]:
        """计算面板数据

        对多只 ETF 分别计算所有因子，返回 ``{etf_code: factor_df}``。

        Parameters
        ----------
        dfs : dict[str, DataFrame]
            ``{etf_code: df}`` 字典。
        factor_codes : list[str]
            因子代码列表。
        **kwargs
            透传给因子计算。

        Returns
        -------
        dict[str, DataFrame]
            每只 ETF 对应的因子 DataFrame（列 = 因子代码）。
        """
        if not dfs:
            return {}

        result: Dict[str, pd.DataFrame] = {}
        for etf_code, df in dfs.items():
            try:
                factor_df = self.compute_factors(df, factor_codes, **kwargs)
                result[etf_code] = factor_df
            except Exception as e:
                logger.error(f"面板计算失败 etf={etf_code}: {e}")
                result[etf_code] = pd.DataFrame(columns=factor_codes)

        return result

    # ---------------------------------------------------------------------
    # 辅助方法
    # ---------------------------------------------------------------------
    def available_factors(self) -> List[dict]:
        """返回所有可用因子的元数据"""
        return FactorRegistry.list_all()

    def factor_categories(self) -> List[str]:
        """返回所有因子类别"""
        return FactorRegistry.categories()

    def clear_cache(self) -> None:
        """清空因子实例缓存"""
        self._factor_cache.clear()
        logger.debug("因子实例缓存已清空")


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("engine_test")

    # 导入动量因子（触发注册）
    from analysis.factors.momentum import RetNFactor, MomAccelerationFactor, MADeviationFactor

    engine = FactorEngine()
    log.info(f"可用因子数量: {len(engine.available_factors())}")
    log.info(f"因子类别: {engine.factor_categories()}")

    # ---- 合成数据 ----
    np.random.seed(42)
    n = 252
    close = np.cumprod(1 + np.random.randn(n) * 0.01 + 0.001) * 10
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "close": close,
        "volume": np.random.randint(1e6, 1e7, n),
    })

    # ---- 单因子计算 ----
    ret_series = engine.compute_factor(df, "ret_n", period=20)
    log.info(f"\n单因子计算 (ret_n): 长度={len(ret_series)}, 最新值={ret_series.iloc[-1]:.4%}")
    assert len(ret_series) == len(df), "长度应一致"

    # ---- 多因子计算 ----
    factor_codes = ["ret_n", "mom_acceleration", "ma_deviation"]
    factor_df = engine.compute_factors(df, factor_codes)
    log.info(f"\n多因子计算: shape={factor_df.shape}")
    log.info(f"  列名: {list(factor_df.columns)}")
    log.info(f"  最后一行:\n{factor_df.iloc[-1]}")
    assert factor_df.shape == (len(df), len(factor_codes)), "形状不正确"
    assert list(factor_df.columns) == factor_codes, "列名不正确"

    # ---- 截面计算 ----
    # 构造 3 只 ETF 的数据
    dfs = {}
    for i, code in enumerate(["510300", "159915", "588000"]):
        c = close * (1 + i * 0.05)  # 不同的价格水平
        dfs[code] = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=n),
            "close": c,
            "volume": np.random.randint(1e6, 1e7, n),
        })

    cross = engine.compute_cross_section(dfs, factor_codes)
    log.info(f"\n截面计算: shape={cross.shape}")
    log.info(f"  index={list(cross.index)}")
    log.info(f"  数据:\n{cross}")
    assert cross.shape == (3, 3), "截面形状应为 3x3"
    assert list(cross.index) == ["510300", "159915", "588000"], "索引应为 ETF 代码"

    # 指定日期
    target_date = "2024-10-01"
    cross_date = engine.compute_cross_section(dfs, factor_codes, date=target_date)
    log.info(f"\n指定日期截面 ({target_date}): shape={cross_date.shape}")

    # ---- 面板计算 ----
    panel = engine.compute_panel(dfs, factor_codes)
    log.info(f"\n面板计算: ETF 数量={len(panel)}")
    for code, fdf in panel.items():
        log.info(f"  {code}: shape={fdf.shape}, 列={list(fdf.columns)}")
    assert len(panel) == 3, "应有 3 只 ETF"
    for code in dfs:
        assert code in panel, f"缺少 ETF {code}"
        assert panel[code].shape[0] == len(dfs[code]), f"{code} 长度不一致"

    # ---- 缓存测试 ----
    log.info(f"\n缓存大小: {len(engine._factor_cache)}")
    engine.clear_cache()
    log.info(f"清空后缓存大小: {len(engine._factor_cache)}")

    # ---- 异常情况 ----
    try:
        engine.compute_factor(df, "nonexistent_factor")
        log.error("应抛出 KeyError 但未抛出")
    except KeyError as e:
        log.info(f"正确捕获未知因子: {e}")

    log.info("\n=== engine.py 冒烟测试通过 ===")
