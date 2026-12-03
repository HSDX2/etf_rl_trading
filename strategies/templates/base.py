"""策略模板基类与模板管理器

定义策略模板的数据结构和统一的注册 / 查询 / 填充 / 校验接口，
供规则策略、网格策略、轮动策略等各类模板复用。

设计要点
--------
1. **统一数据类**：``StrategyTemplate`` 描述模板元信息 + 代码模板字符串。
2. **模板管理器**：``TemplateManager`` 负责注册、查询、分类、参数校验、
   模板填充，是上层 AI 策略生成器的核心依赖。
3. **参数校验**：基于模板声明的 ``params`` 做类型 / 范围校验，
   避免非法参数生成错误代码。
4. **安全填充**：使用 ``str.format_map`` 进行占位符替换，
   填充结果用 ``ast.parse`` 验证语法合法性（规则类模板）。
"""
from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# =========================================================================
# 1. 策略模板数据类
# =========================================================================
@dataclass
class StrategyTemplate:
    """策略模板元数据 + 代码模板

    Attributes
    ----------
    template_id : str
        模板唯一标识（如 ``"ma_cross"``）。
    name : str
        模板显示名称（如 ``"MA 金叉死叉"``）。
    category : str
        模板类别：``"rule"`` / ``"grid"`` / ``"rotation"``。
    description : str
        模板功能描述。
    params : list[dict]
        参数定义列表，每个参数包含：
        ``{name, type, default, description, min, max}``。
    code_template : str
        Python 代码模板字符串，使用 ``{param_name}`` 占位。
        规则类模板应生成完整的函数定义（函数名用 ``{fn_name}`` 占位）；
        网格 / 轮动模板生成配置字典字符串。
    use_case : str
        适用场景描述（趋势市 / 震荡市 / 行业轮动等）。
    risk_note : str
        风险提示（如 "震荡市易反复打脸"）。
    """
    template_id: str
    name: str
    category: str
    description: str
    params: List[Dict[str, Any]]
    code_template: str
    use_case: str = ""
    risk_note: str = ""

    def param_names(self) -> List[str]:
        """返回所有参数名列表"""
        return [p["name"] for p in self.params]

    def default_params(self) -> Dict[str, Any]:
        """返回默认参数字典"""
        return {p["name"]: p["default"] for p in self.params}


# =========================================================================
# 2. 模板管理器
# =========================================================================
class TemplateManager:
    """策略模板管理器

    负责模板的注册、查询、分类列举、参数校验与模板填充。

    Examples
    --------
    >>> mgr = TemplateManager()
    >>> mgr.register(some_template)
    >>> code = mgr.fill_template("ma_cross", {"short_period": 5, "long_period": 20})
    >>> mgr.validate_params("ma_cross", {"short_period": 3})
    True
    """

    def __init__(self) -> None:
        self._templates: Dict[str, StrategyTemplate] = {}

    # ---------------------------------------------------------------------
    # 注册 / 查询
    # ---------------------------------------------------------------------
    def register(self, template: StrategyTemplate) -> None:
        """注册一个策略模板

        Parameters
        ----------
        template : StrategyTemplate
            模板实例。

        Raises
        ------
        ValueError
            当 ``template_id`` 已存在时抛出。
        """
        if template.template_id in self._templates:
            raise ValueError(
                f"模板 {template.template_id} 已存在，不可重复注册"
            )
        self._templates[template.template_id] = template
        logger.debug(f"已注册模板: {template.template_id} ({template.name})")

    def get(self, template_id: str) -> StrategyTemplate:
        """根据 ID 获取模板

        Parameters
        ----------
        template_id : str
            模板 ID。

        Returns
        -------
        StrategyTemplate

        Raises
        ------
        KeyError
            模板不存在时抛出。
        """
        if template_id not in self._templates:
            raise KeyError(f"模板不存在: {template_id}")
        return self._templates[template_id]

    def list_all(self) -> List[StrategyTemplate]:
        """列出所有已注册模板"""
        return list(self._templates.values())

    def list_by_category(self, category: str) -> List[StrategyTemplate]:
        """按类别列出模板

        Parameters
        ----------
        category : str
            类别名（``"rule"`` / ``"grid"`` / ``"rotation"``）。
        """
        return [t for t in self._templates.values() if t.category == category]

    # ---------------------------------------------------------------------
    # 参数校验
    # ---------------------------------------------------------------------
    def validate_params(self, template_id: str,
                        params: Dict[str, Any]) -> bool:
        """校验参数是否合法

        校验项：
        - 所有必填参数都已提供（或有默认值）
        - 参数类型匹配
        - 参数值在 [min, max] 范围内（数值型参数）

        Parameters
        ----------
        template_id : str
            模板 ID。
        params : dict
            待校验参数字典。

        Returns
        -------
        bool
            ``True`` 表示校验通过。

        Raises
        ------
        ValueError
            校验失败时抛出，附带具体原因。
        """
        template = self.get(template_id)

        for pdef in template.params:
            name = pdef["name"]
            ptype = pdef["type"]
            value = params.get(name, pdef["default"])

            # 类型校验
            if ptype == "int":
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(
                        f"参数 {name} 类型错误：期望 int，实际 {type(value).__name__}"
                    )
            elif ptype == "float":
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(
                        f"参数 {name} 类型错误：期望 float，实际 {type(value).__name__}"
                    )
            elif ptype == "str":
                if not isinstance(value, str):
                    raise ValueError(
                        f"参数 {name} 类型错误：期望 str，实际 {type(value).__name__}"
                    )
            elif ptype == "list":
                if not isinstance(value, list):
                    raise ValueError(
                        f"参数 {name} 类型错误：期望 list，实际 {type(value).__name__}"
                    )
            # 其他类型暂不做强校验

            # 范围校验（数值型）
            if ptype in ("int", "float"):
                pmin = pdef.get("min")
                pmax = pdef.get("max")
                if pmin is not None and value < pmin:
                    raise ValueError(
                        f"参数 {name} = {value} 小于最小值 {pmin}"
                    )
                if pmax is not None and value > pmax:
                    raise ValueError(
                        f"参数 {name} = {value} 大于最大值 {pmax}"
                    )

        # 检查是否有未知参数
        known = set(template.param_names())
        unknown = set(params.keys()) - known
        if unknown:
            raise ValueError(f"未知参数: {unknown}")

        return True

    # ---------------------------------------------------------------------
    # 模板填充
    # ---------------------------------------------------------------------
    def fill_template(self, template_id: str,
                      params: Optional[Dict[str, Any]] = None,
                      fn_name: str = "generated_policy") -> str:
        """用参数填充模板，返回生成的代码 / 配置字符串

        Parameters
        ----------
        template_id : str
            模板 ID。
        params : dict, optional
            参数字典。缺省时使用模板默认值。
        fn_name : str
            生成的函数名（规则类模板使用，默认 ``"generated_policy"``）。

        Returns
        -------
        str
            填充后的代码字符串。
        """
        template = self.get(template_id)

        # 合并默认参数
        merged = template.default_params()
        if params:
            merged.update(params)

        # 校验
        self.validate_params(template_id, merged)

        # 加入 fn_name（规则模板使用）
        merged["fn_name"] = fn_name

        # 填充模板
        try:
            code = template.code_template.format_map(merged)
        except KeyError as e:
            raise ValueError(f"模板填充失败，缺少占位符: {e}") from e

        # 规则类模板额外做语法校验
        if template.category == "rule":
            try:
                ast.parse(code)
            except SyntaxError as e:
                raise ValueError(
                    f"模板 {template_id} 生成的代码语法错误: {e}"
                ) from e

        return code


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("base_test")

    # 构造一个简单模板用于测试
    test_template = StrategyTemplate(
        template_id="test_rule",
        name="测试规则",
        category="rule",
        description="用于冒烟测试的简单规则模板",
        params=[
            {"name": "threshold", "type": "float", "default": 0.02,
             "description": "阈值", "min": 0.0, "max": 1.0},
            {"name": "lookback", "type": "int", "default": 20,
             "description": "回看期", "min": 2, "max": 250},
        ],
        code_template=(
            "def {fn_name}(obs):\n"
            "    if obs[0] > {threshold}:\n"
            "        return 1\n"
            "    return 0\n"
        ),
        use_case="测试",
        risk_note="无",
    )

    mgr = TemplateManager()
    mgr.register(test_template)
    log.info(f"已注册模板数: {len(mgr.list_all())}")

    # 查询
    t = mgr.get("test_rule")
    log.info(f"查询模板: {t.name}, 类别: {t.category}")

    # 分类列举
    rule_templates = mgr.list_by_category("rule")
    log.info(f"rule 类别模板数: {len(rule_templates)}")

    # 参数校验 - 合法
    assert mgr.validate_params("test_rule", {"threshold": 0.05, "lookback": 10})
    log.info("合法参数校验通过")

    # 参数校验 - 非法（越界）
    try:
        mgr.validate_params("test_rule", {"threshold": 2.0})
        log.error("越界参数未被拦截！")
    except ValueError as e:
        log.info(f"越界参数正确拦截: {e}")

    # 参数校验 - 未知参数
    try:
        mgr.validate_params("test_rule", {"unknown_param": 1})
        log.error("未知参数未被拦截！")
    except ValueError as e:
        log.info(f"未知参数正确拦截: {e}")

    # 模板填充
    code = mgr.fill_template("test_rule",
                             {"threshold": 0.03, "lookback": 10},
                             fn_name="my_policy")
    log.info("填充后的代码:\n" + code)

    # 验证语法
    ast.parse(code)
    log.info("生成代码语法校验通过")

    log.info("=== base.py 冒烟测试通过 ===")
