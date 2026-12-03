"""ETF 因子库

提供因子计算、预处理、批量计算等基础设施，支持动量、波动、成交量、
趋势、估值、质量等多类因子的统一管理和计算。

模块结构
--------
- ``factor_base``: 因子基类、注册表、注册装饰器
- ``engine``: 因子批量计算引擎（单因子/多因子/截面/面板）
- ``preprocessing``: 因子预处理工具（标准化/缩尾/缺失值/中性化）
- ``momentum``: 动量类因子
- ``volatility``: 波动率类因子
- ``volume_flow``: 成交量/资金流类因子
- ``trend``: 趋势类因子
- ``fundamental``: 估值类和质量类因子

快速开始
--------
>>> from analysis.factors import FactorEngine, FactorRegistry
>>> engine = FactorEngine()
>>> factor_df = engine.compute_factors(df, ["ret_n", "ma_deviation"])
>>> all_factors = FactorRegistry.list_all()
"""

# 基础框架
from .factor_base import (
    FactorBase,
    FactorRegistry,
    register_factor,
)

# 计算引擎
from .engine import FactorEngine

# 预处理工具
from .preprocessing import (
    standardize_zscore,
    standardize_rank,
    standardize_minmax,
    winsorize,
    mad_outlier,
    fill_na,
    neutralize_by_group,
    neutralize_linear,
    preprocess_factor_matrix,
)

# 导入因子模块（触发装饰器注册）
from . import momentum
from . import volatility
from . import volume_flow
from . import trend
from . import fundamental

__all__ = [
    # 基础框架
    "FactorBase",
    "FactorRegistry",
    "register_factor",
    # 计算引擎
    "FactorEngine",
    # 预处理
    "standardize_zscore",
    "standardize_rank",
    "standardize_minmax",
    "winsorize",
    "mad_outlier",
    "fill_na",
    "neutralize_by_group",
    "neutralize_linear",
    "preprocess_factor_matrix",
    # 因子模块
    "momentum",
    "volatility",
    "volume_flow",
    "trend",
    "fundamental",
]
