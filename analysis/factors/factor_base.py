"""因子库基础框架

定义因子抽象基类、因子注册表和注册装饰器，为后续各类因子（动量、波动、
成交量、趋势、估值、质量等）提供统一的接口规范。

设计要点
--------
1. **FactorBase 抽象基类**：统一因子元数据（name/code/category/...）
   和计算接口（compute / current_value / to_dict）。
2. **FactorRegistry 注册表**：集中管理所有因子类，支持按代码查询、
   按类别筛选、列出全部元数据。
3. **@register_factor 装饰器**：因子类定义时自动注册，避免手动维护列表。
4. **数据需求声明**：每个因子通过 ``data_requirements`` 声明所需数据列，
   便于引擎在计算前做校验。
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Type

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 因子抽象基类
# =========================================================================
class FactorBase(ABC):
    """因子抽象基类

    所有具体因子都必须继承此类，并实现 ``compute`` 方法。

    类属性（子类需覆盖）
    --------------------
    name : str
        因子名称，如 "20日收益率"。
    code : str
        因子代码，如 "ret_20"，全局唯一。
    category : str
        因子类别，可选：momentum / volatility / volume / trend /
        valuation / quality。
    description : str
        因子详细描述。
    formula : str
        计算公式的文字描述。
    data_requirements : List[str]
        计算所需的数据列名，如 ["close", "volume"]。
    value_range : Tuple[float, float]
        因子典型取值范围，如 (-1.0, 1.0)。
    higher_is_better : bool
        因子值越大越好（True）还是越小越好（False）。
    """

    name: str = ""
    code: str = ""
    category: str = ""
    description: str = ""
    formula: str = ""
    data_requirements: List[str] = []
    value_range: Tuple[float, float] = (-np.inf, np.inf)
    higher_is_better: bool = True

    @abstractmethod
    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算因子序列

        Parameters
        ----------
        df : DataFrame
            行情数据 DataFrame，需包含 ``data_requirements`` 中声明的列。
        **kwargs
            额外参数，可覆盖因子的默认参数（如 period）。

        Returns
        -------
        pd.Series
            因子值序列，与 ``df`` 等长、同索引。
        """
        raise NotImplementedError

    def current_value(self, df: pd.DataFrame, **kwargs) -> float:
        """获取最新（最后一行）因子值

        Parameters
        ----------
        df : DataFrame
            行情数据。
        **kwargs
            透传给 ``compute``。

        Returns
        -------
        float
            最新因子值；数据不足时返回 NaN。
        """
        series = self.compute(df, **kwargs)
        if series is None or series.empty:
            return float("nan")
        last_valid = series.dropna()
        if last_valid.empty:
            return float("nan")
        return float(last_valid.iloc[-1])

    def to_dict(self) -> dict:
        """返回因子元数据字典

        Returns
        -------
        dict
            包含 name / code / category / description / formula /
            data_requirements / value_range / higher_is_better。
        """
        return {
            "name": self.name,
            "code": self.code,
            "category": self.category,
            "description": self.description,
            "formula": self.formula,
            "data_requirements": list(self.data_requirements),
            "value_range": list(self.value_range),
            "higher_is_better": self.higher_is_better,
        }

    def _validate_data(self, df: pd.DataFrame) -> bool:
        """校验数据是否包含所需列

        Parameters
        ----------
        df : DataFrame
            待校验数据。

        Returns
        -------
        bool
            数据是否满足要求。
        """
        if df is None or df.empty:
            return False
        required = set(self.data_requirements)
        return required.issubset(set(df.columns))

    def __repr__(self) -> str:
        return f"<Factor {self.code} ({self.name})>"


# =========================================================================
# 2. 因子注册表
# =========================================================================
class FactorRegistry:
    """因子注册表

    集中管理所有因子类，提供注册、查询、列表等功能。

    使用方式
    --------
    >>> @register_factor
    ... class MyFactor(FactorBase):
    ...     code = "my_factor"
    ...     ...
    >>> FactorRegistry.get("my_factor")
    >>> FactorRegistry.list_all()
    """

    _registry: Dict[str, Type[FactorBase]] = {}

    @classmethod
    def register(cls, factor_cls: Type[FactorBase]) -> Type[FactorBase]:
        """注册一个因子类

        Parameters
        ----------
        factor_cls : Type[FactorBase]
            因子类（不是实例）。

        Returns
        -------
        Type[FactorBase]
            原因子类（支持装饰器用法）。

        Raises
        ------
        ValueError
            因子代码重复或无效。
        """
        code = getattr(factor_cls, "code", "")
        if not code:
            raise ValueError(
                f"因子类 {factor_cls.__name__} 未定义 code 属性，无法注册"
            )
        if code in cls._registry:
            logger.warning(
                f"因子代码 '{code}' 已存在（{cls._registry[code].__name__}），"
                f"将被 {factor_cls.__name__} 覆盖"
            )
        cls._registry[code] = factor_cls
        logger.debug(f"因子已注册: {code} ({factor_cls.__name__})")
        return factor_cls

    @classmethod
    def get(cls, code: str) -> Type[FactorBase]:
        """根据因子代码获取因子类

        Parameters
        ----------
        code : str
            因子代码。

        Returns
        -------
        Type[FactorBase]
            因子类。

        Raises
        ------
        KeyError
            因子代码不存在。
        """
        if code not in cls._registry:
            available = ", ".join(sorted(cls._registry.keys())) or "（空）"
            raise KeyError(
                f"未找到因子代码 '{code}'，已注册因子: {available}"
            )
        return cls._registry[code]

    @classmethod
    def create(cls, code: str) -> FactorBase:
        """根据因子代码创建因子实例

        Parameters
        ----------
        code : str
            因子代码。

        Returns
        -------
        FactorBase
            因子实例。
        """
        factor_cls = cls.get(code)
        return factor_cls()

    @classmethod
    def has(cls, code: str) -> bool:
        """判断因子是否已注册

        Parameters
        ----------
        code : str
            因子代码。

        Returns
        -------
        bool
        """
        return code in cls._registry

    @classmethod
    def list_all(cls) -> List[dict]:
        """返回所有因子的元数据列表

        Returns
        -------
        List[dict]
            每个元素为因子元数据字典（按 code 排序）。
        """
        result = []
        for code in sorted(cls._registry.keys()):
            factor_cls = cls._registry[code]
            try:
                instance = factor_cls()
                result.append(instance.to_dict())
            except Exception as e:
                logger.warning(f"获取因子 {code} 元数据失败: {e}")
                result.append({
                    "code": code,
                    "name": factor_cls.__name__,
                    "category": getattr(factor_cls, "category", ""),
                    "description": "",
                    "formula": "",
                    "data_requirements": [],
                    "value_range": [-float("inf"), float("inf")],
                    "higher_is_better": True,
                })
        return result

    @classmethod
    def list_by_category(cls, category: str) -> List[dict]:
        """按类别筛选因子元数据

        Parameters
        ----------
        category : str
            因子类别。

        Returns
        -------
        List[dict]
            该类别下的所有因子元数据。
        """
        all_factors = cls.list_all()
        return [f for f in all_factors if f.get("category") == category]

    @classmethod
    def categories(cls) -> List[str]:
        """返回所有已注册因子的类别列表

        Returns
        -------
        List[str]
            去重后的类别列表（按字母排序）。
        """
        cats = set()
        for factor_cls in cls._registry.values():
            cat = getattr(factor_cls, "category", "")
            if cat:
                cats.add(cat)
        return sorted(cats)

    @classmethod
    def clear(cls) -> None:
        """清空注册表（主要用于测试）"""
        cls._registry.clear()
        logger.debug("因子注册表已清空")

    @classmethod
    def count(cls) -> int:
        """返回已注册因子数量"""
        return len(cls._registry)


# =========================================================================
# 3. 注册装饰器
# =========================================================================
def register_factor(cls: Type[FactorBase]) -> Type[FactorBase]:
    """因子类注册装饰器

    在因子类定义上方使用，自动将其注册到 ``FactorRegistry``。

    Examples
    --------
    >>> @register_factor
    ... class Ret20Factor(FactorBase):
    ...     name = "20日收益率"
    ...     code = "ret_20"
    ...     category = "momentum"
    ...     ...
    """
    return FactorRegistry.register(cls)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("factor_base_test")

    # ---- 构造一个测试因子 ----
    @register_factor
    class TestFactor(FactorBase):
        name = "测试因子"
        code = "test_factor"
        category = "momentum"
        description = "用于冒烟测试的简单因子（收盘价除以100）"
        formula = "close / 100"
        data_requirements = ["close"]
        value_range = (0.0, 10.0)
        higher_is_better = True

        def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
            if not self._validate_data(df):
                return pd.Series(dtype=float, index=df.index if df is not None else [])
            return df["close"].astype(float) / 100.0

    log.info(f"已注册因子数量: {FactorRegistry.count()}")
    log.info(f"所有类别: {FactorRegistry.categories()}")

    # ---- 查询 ----
    factor_cls = FactorRegistry.get("test_factor")
    log.info(f"查询 test_factor: {factor_cls.__name__}")

    # ---- 实例化 ----
    factor = FactorRegistry.create("test_factor")
    log.info(f"实例: {factor}")
    log.info(f"元数据: {factor.to_dict()}")

    # ---- 计算 ----
    np.random.seed(42)
    n = 100
    close = np.cumprod(1 + np.random.randn(n) * 0.01 + 0.001) * 10
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "close": close,
        "volume": np.random.randint(1e6, 1e7, n),
    })
    series = factor.compute(df)
    log.info(f"因子序列长度: {len(series)}, 最新值: {factor.current_value(df):.4f}")
    assert len(series) == len(df), "因子序列长度应与 df 一致"
    assert abs(series.iloc[-1] - close[-1] / 100) < 1e-8, "因子计算错误"

    # ---- 列表 ----
    all_factors = FactorRegistry.list_all()
    log.info(f"所有因子元数据: {len(all_factors)} 个")
    for f in all_factors:
        log.info(f"  - {f['code']}: {f['name']} ({f['category']})")

    # ---- 按类别 ----
    mom_factors = FactorRegistry.list_by_category("momentum")
    log.info(f"动量类因子: {len(mom_factors)} 个")

    # ---- 异常情况 ----
    try:
        FactorRegistry.get("nonexistent")
        log.error("应抛出 KeyError 但未抛出")
    except KeyError as e:
        log.info(f"正确捕获未知因子异常: {e}")

    # 清理测试因子
    FactorRegistry.clear()
    log.info(f"清理后注册因子数量: {FactorRegistry.count()}")

    log.info("\n=== factor_base.py 冒烟测试通过 ===")
