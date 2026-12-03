"""AI 策略生成器（Task 2 + Task 3 + Task 4）

基于 LLM 的自然语言策略生成、自动验证与多轮对话管理。

模块结构
--------
1. **LLMClient**：OpenAI 兼容格式的 LLM 客户端封装，支持 DeepSeek / Qwen / 智谱等。
2. **parse_intent**：意图解析，从自然语言中提取策略类型、模板 ID、参数等。
3. **StrategyGenerator**：策略生成器，匹配模板、填充参数、处理额外条件。
4. **StrategyValidator**：策略验证器，语法检查 + 冒烟回测 + 自动修复。
5. **ConversationManager**：多轮对话管理，支持生成、调参、加条件、回退等操作。

设计要点
--------
- LLM 未配置时优雅降级，核心功能（模板匹配、参数填充、回测验证）仍可用。
- 所有函数均有合理默认值，便于快速接入。
- 代码风格与 ``analysis/risk_manager.py`` 保持一致。
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import logging
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# =========================================================================
# 0. 全局限速 / 退避重试 / 结果缓存
#    —— 避免触发火山方舟等平台的"流量突发保护"（request burst）
# =========================================================================
# 需要退避重试的 HTTP 状态码（限流、服务端波动、网关超时等）
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
# 响应体中命中即视为限流/突发保护的关键词（大小写不敏感）
_BURST_KEYWORDS = (
    "request burst",
    "system protection",
    "too many requests",
    "rate limit",
    "rate-limit",
    "throttl",
    "流量保护",
    "突发",
    "限流",
    "请求过于频繁",
)


def _is_throttled(status_code: int, body: str) -> bool:
    """判断响应是否属于限流 / 流量突发保护，需要退避重试。"""
    if status_code in _RETRYABLE_STATUS:
        return True
    low = (body or "").lower()
    return any(k in low for k in _BURST_KEYWORDS)


def _parse_retry_after(resp: Any) -> Optional[float]:
    """解析 Retry-After 响应头（秒），无则返回 None。"""
    try:
        val = resp.headers.get("Retry-After")
    except Exception:
        return None
    if not val:
        return None
    try:
        return max(0.0, float(val))
    except (TypeError, ValueError):
        return None


class _RateLimiter:
    """全局串行限速器（进程内单例，被所有 LLMClient 实例共享）。

    - **串行化**：同一时刻最多一个请求在途，杜绝并发突发；
    - **最小间隔**：任意两次请求之间强制间隔 ``min_interval`` 秒；
    - **抖动**：附加随机抖动，避免固定节奏被判定为突发流量。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._min_interval = 1.2
        self._jitter = 0.3

    def configure(self, min_interval: float, jitter: float) -> None:
        self._min_interval = max(0.0, float(min_interval))
        self._jitter = max(0.0, float(jitter))

    def wait(self) -> None:
        """阻塞至可以发起下一次请求（持锁期间天然串行化）。"""
        with self._lock:
            now = time.monotonic()
            delay = self._min_interval - (now - self._last_ts)
            if delay > 0:
                time.sleep(delay)
            if self._jitter > 0:
                time.sleep(random.uniform(0.0, self._jitter))
            self._last_ts = time.monotonic()


# 模块级单例：全局限速，跨实例生效
_RATE_LIMITER = _RateLimiter()

# 简单响应缓存：相同 (model, messages, temperature, max_tokens) 在 TTL 内直接复用，
# 减少重复请求量（如重复点击、意图解析重复调用）。
_CACHE: Dict[str, tuple] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX_ENTRIES = 128


# =========================================================================
# 1. LLM 客户端封装
# =========================================================================
class LLMClient:
    """OpenAI 兼容格式的 LLM 客户端封装

    支持 DeepSeek、Qwen、智谱、通义等所有兼容 OpenAI Chat Completions
    接口的大模型服务。未配置 API Key 时所有调用返回友好错误，不崩溃。

    Parameters
    ----------
    api_key : str, optional
        API Key。None 或空时从 settings 读取。
    base_url : str, optional
        API 基础地址。默认从 settings 读取。
    model : str, optional
        模型名称。默认从 settings 读取。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        try:
            from config.settings import get_settings
            settings = get_settings()
        except Exception:
            settings = None  # type: ignore

        self.api_key = api_key or (settings.LLM_API_KEY if settings else "")
        self.base_url = base_url or (settings.LLM_BASE_URL if settings else "https://api.deepseek.com/v1")
        self.model = model or (settings.LLM_MODEL if settings else "deepseek-chat")
        self.temperature = (settings.LLM_TEMPERATURE if settings else 0.2)
        self.max_tokens = (settings.LLM_MAX_TOKENS if settings else 2048)

        # 限速 / 重试 / 缓存 参数（避免流量突发保护）
        self.min_interval = float(getattr(settings, "LLM_MIN_INTERVAL", 1.2)) if settings else 1.2
        self.jitter = float(getattr(settings, "LLM_REQUEST_JITTER", 0.3)) if settings else 0.3
        self.max_retries = max(1, int(getattr(settings, "LLM_MAX_RETRIES", 4))) if settings else 4
        self.retry_base_delay = float(getattr(settings, "LLM_RETRY_BASE_DELAY", 1.5)) if settings else 1.5
        self.request_timeout = float(getattr(settings, "LLM_REQUEST_TIMEOUT", 60)) if settings else 60
        self.cache_enabled = bool(getattr(settings, "LLM_CACHE_ENABLED", True)) if settings else True
        self.cache_ttl = float(getattr(settings, "LLM_CACHE_TTL", 120)) if settings else 120
        _RATE_LIMITER.configure(self.min_interval, self.jitter)

        # 规范化 base_url：确保以 /v1 结尾的路径正确拼接
        self._chat_url = self._build_chat_url(self.base_url)

        # 延迟导入 requests，避免未安装时报错
        self._requests = None
        try:
            import requests  # noqa: F401
            self._requests = __import__("requests")
        except ImportError:
            logger.warning("requests 未安装，LLM 调用将不可用")

    # ---------------------------------------------------------------------
    @staticmethod
    def _build_chat_url(base_url: str) -> str:
        """根据 base_url 构造 chat completions 端点

        兼容多种写法：
        - ``https://api.deepseek.com/v1``             -> ``.../v1/chat/completions``
        - ``https://api.openai.com/v1``               -> ``.../v1/chat/completions``
        - ``https://ark.cn-beijing.volces.com/api/v3``-> ``.../api/v3/chat/completions``
        - ``https://xxx/v1/chat/completions``         -> 原样返回
        """
        url = base_url.rstrip("/")
        if url.endswith("/chat/completions"):
            return url
        # 已带版本号（/v1、/v3、/api/v3 等）时不再重复追加
        if re.search(r"/v\d+$", url):
            return url + "/chat/completions"
        return url + "/v1/chat/completions"

    # ---------------------------------------------------------------------
    @property
    def available(self) -> bool:
        """LLM 是否可用（有 API Key 且 requests 已安装）"""
        return bool(self.api_key and self._requests is not None)

    # ---------------------------------------------------------------------
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """调用 LLM 聊天接口，返回文本内容

        Parameters
        ----------
        messages : list[dict]
            OpenAI 格式的消息列表，如 ``[{"role": "user", "content": "..."}]``。
        temperature : float, optional
            采样温度。默认使用配置值。
        max_tokens : int, optional
            最大生成长度。默认使用配置值。

        Returns
        -------
        str
            模型返回的文本内容。调用失败时返回空字符串并记录日志。
        """
        if not self.available:
            logger.warning("LLM 不可用（未配置 API Key 或缺少 requests 库）")
            return ""

        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # 命中缓存直接返回，减少请求量
        cache_key = self._cache_key(payload)
        cached = self._cache_get(cache_key)
        if cached is not None:
            logger.debug("LLM 命中缓存，跳过网络请求")
            return cached

        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            # 全局限速：串行 + 最小间隔 + 抖动，避免流量突发
            _RATE_LIMITER.wait()
            try:
                resp = self._requests.post(
                    self._chat_url,
                    headers=headers,
                    json=payload,
                    timeout=self.request_timeout,
                )
                status = resp.status_code

                if _is_throttled(status, resp.text):
                    if attempt < self.max_retries:
                        delay = _parse_retry_after(resp)
                        if delay is None:
                            delay = self.retry_base_delay * (2 ** (attempt - 1))
                        delay += random.uniform(0.0, 0.5)
                        logger.warning(
                            f"LLM 触发限流/服务波动（HTTP {status}），"
                            f"{delay:.1f}s 后重试（{attempt}/{self.max_retries - 1}）"
                        )
                        time.sleep(delay)
                        continue
                    last_error = f"HTTP {status} 多次限流"
                    logger.error(f"LLM 重试耗尽，放弃：{last_error}")
                    break

                if status >= 400:
                    logger.error(f"LLM 调用失败 HTTP {status}: {resp.text[:200]}")
                    return ""

                data = resp.json()
                content = data["choices"][0]["message"]["content"].strip()
                self._cache_put(cache_key, content)
                return content

            except Exception as e:
                last_error = str(e)
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)
                    logger.warning(
                        f"LLM 调用异常：{e}，{delay:.1f}s 后重试"
                        f"（{attempt}/{self.max_retries - 1}）"
                    )
                    time.sleep(delay)
                    continue
                logger.error(f"LLM 调用失败：{e}")
                break

        if last_error:
            logger.error(f"LLM 调用最终失败：{last_error}")
        return ""

    # ---------------------------------------------------------------------
    @staticmethod
    def _cache_key(payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        if not self.cache_enabled:
            return None
        with _CACHE_LOCK:
            item = _CACHE.get(key)
            if item is None:
                return None
            ts, val = item
            if time.monotonic() - ts > self.cache_ttl:
                _CACHE.pop(key, None)
                return None
            return val

    def _cache_put(self, key: str, value: str) -> None:
        if not self.cache_enabled or not value:
            return
        with _CACHE_LOCK:
            if len(_CACHE) >= _CACHE_MAX_ENTRIES:
                oldest = min(_CACHE.items(), key=lambda kv: kv[1][0])[0]
                _CACHE.pop(oldest, None)
            _CACHE[key] = (time.monotonic(), value)


# =========================================================================
# 2. 意图解析
# =========================================================================
# 关键词映射表（用于 LLM 不可用时的 fallback）
_INTENT_KEYWORDS: Dict[str, List[str]] = {
    "ma_cross": ["均线", "金叉", "死叉", "ma", "moving average", "双均线"],
    "rsi_oversold_overbought": ["rsi", "超买", "超卖", "相对强弱"],
    "macd_trend": ["macd", "指数平滑", "异同移动"],
    "bollinger_mean_reversion": ["布林", "boll", "布林带", "均值回归"],
    "ma_volume_filter": ["成交量", "量能", "放量", "volume"],
    "momentum_breakout": ["动量", "突破", "breakout", "momentum"],
    "atr_trend_following": ["atr", "趋势跟踪", "真实波幅"],
}

_TYPE_KEYWORDS: Dict[str, List[str]] = {
    "rule": ["规则", "指标", "技术", "金叉", "死叉", "rsi", "macd", "布林", "均线"],
    "grid": ["网格", "grid", "高抛低吸", "震荡"],
    "rotation": ["轮动", "rotation", "行业轮动", "切换"],
}


def parse_intent(
    user_input: str,
    llm_client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """从自然语言中解析策略意图

    优先使用 LLM 解析，LLM 不可用时回退到关键词匹配。

    Parameters
    ----------
    user_input : str
        用户自然语言输入。
    llm_client : LLMClient, optional
        LLM 客户端实例。None 时尝试创建默认实例。

    Returns
    -------
    dict
        解析结果，结构为::

            {
                "strategy_type": "rule"/"grid"/"rotation",
                "template_id": "ma_cross"/etc,
                "params": {param_name: value},
                "extra_conditions": ["成交量放大", ...],
                "confidence": 0.0~1.0
            }
    """
    text = user_input.strip()
    if not text:
        return _empty_intent("输入为空")

    # 优先尝试 LLM 解析
    if llm_client is None:
        try:
            llm_client = LLMClient()
        except Exception:
            llm_client = None

    if llm_client and llm_client.available:
        result = _parse_intent_with_llm(text, llm_client)
        if result and result.get("template_id"):
            return result

    # fallback：关键词匹配
    return _parse_intent_keyword(text)


def _empty_intent(reason: str = "") -> Dict[str, Any]:
    """空意图结果"""
    return {
        "strategy_type": "rule",
        "template_id": "ma_cross",
        "params": {},
        "extra_conditions": [],
        "confidence": 0.0,
        "error": reason,
    }


def _parse_intent_with_llm(
    text: str,
    llm_client: LLMClient,
) -> Dict[str, Any]:
    """使用 LLM 解析意图"""
    system_prompt = (
        "你是一个 ETF 量化策略意图解析器。请从用户输入中提取策略意图，"
        "输出严格的 JSON 格式，不要包含任何其他文字。\n"
        "可用模板 ID：\n"
        "  规则策略(rule): ma_cross(MA金叉死叉), rsi_oversold_overbought(RSI超买超卖),\n"
        "    macd_trend(MACD趋势), bollinger_mean_reversion(布林带均值回归),\n"
        "    ma_volume_filter(双均线+成交量过滤), momentum_breakout(动量突破),\n"
        "    atr_trend_following(ATR趋势跟踪)\n"
        "  网格策略(grid): grid_basic(基础网格)\n"
        "  轮动策略(rotation): etf_rotation(ETF轮动)\n"
        "输出 JSON 字段：\n"
        "  strategy_type: rule/grid/rotation\n"
        "  template_id: 匹配的模板 ID\n"
        "  params: 提取到的参数字典 {参数名: 值}\n"
        "  extra_conditions: 额外条件列表（如成交量放大、止损等）\n"
        "  confidence: 置信度 0.0~1.0\n"
    )
    user_prompt = f"用户输入：{text}\n请输出 JSON："

    resp = llm_client.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=500,
    )
    if not resp:
        return _empty_intent("LLM 返回为空")

    # 尝试提取 JSON
    try:
        # 去掉可能的 markdown 代码块
        cleaned = resp.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        data = json.loads(cleaned)
        result = {
            "strategy_type": data.get("strategy_type", "rule"),
            "template_id": data.get("template_id", "ma_cross"),
            "params": data.get("params", {}) or {},
            "extra_conditions": data.get("extra_conditions", []) or [],
            "confidence": float(data.get("confidence", 0.5)),
        }
        return result
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"LLM 意图解析 JSON 失败: {e}")
        return _empty_intent(f"JSON 解析失败: {e}")


def _parse_intent_keyword(text: str) -> Dict[str, Any]:
    """基于关键词匹配的 fallback 意图解析"""
    text_lower = text.lower()
    result = _empty_intent("关键词匹配")
    result["confidence"] = 0.3

    # 匹配策略类型
    best_type = "rule"
    best_type_score = 0
    for stype, keywords in _TYPE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > best_type_score:
            best_type_score = score
            best_type = stype
    result["strategy_type"] = best_type

    # 匹配模板 ID
    best_tpl = "ma_cross"
    best_tpl_score = 0
    for tpl_id, keywords in _INTENT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > best_tpl_score:
            best_tpl_score = score
            best_tpl = tpl_id

    if best_type == "grid":
        best_tpl = "grid_basic"
    elif best_type == "rotation":
        best_tpl = "etf_rotation"

    result["template_id"] = best_tpl

    if best_tpl_score > 0:
        result["confidence"] = min(0.8, 0.3 + best_tpl_score * 0.1)

    # 尝试提取数字参数（简单正则）
    params: Dict[str, Any] = {}
    numbers = re.findall(r"(\d+(?:\.\d+)?)", text)
    if numbers:
        # 简单启发：如果提到 RSI，前两个数字可能是超卖/超买
        if "rsi" in text_lower and len(numbers) >= 2:
            try:
                params["oversold"] = float(numbers[0])
                params["overbought"] = float(numbers[1])
            except ValueError:
                pass
        # 如果提到均线/MA，前两个数字可能是短/长周期
        elif ("均线" in text or "ma" in text_lower) and len(numbers) >= 2:
            try:
                params["short_period"] = int(float(numbers[0]))
                params["long_period"] = int(float(numbers[1]))
            except ValueError:
                pass

    result["params"] = params

    # 提取额外条件关键词
    extra_conditions: List[str] = []
    if "成交量" in text or "放量" in text or "量能" in text:
        extra_conditions.append("成交量放大过滤")
    if "止损" in text:
        extra_conditions.append("设置止损")
    if "止盈" in text:
        extra_conditions.append("设置止盈")
    result["extra_conditions"] = extra_conditions

    return result


# =========================================================================
# 3. 策略生成器
# =========================================================================
class StrategyGenerator:
    """AI 策略生成器

    根据用户自然语言输入，匹配模板、填充参数、处理额外条件，
    生成可执行的策略代码或配置。

    Parameters
    ----------
    llm_client : LLMClient, optional
        LLM 客户端实例。None 时创建默认实例。
    template_manager : TemplateManager, optional
        模板管理器实例。None 时使用全局 default_manager。
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        template_manager: Any = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()

        if template_manager is not None:
            self.template_manager = template_manager
        else:
            try:
                from strategies.templates import default_manager
                self.template_manager = default_manager
            except ImportError:
                logger.error("无法导入策略模板管理器")
                self.template_manager = None

    # ---------------------------------------------------------------------
    # 主入口
    # ---------------------------------------------------------------------
    def generate(self, user_input: str) -> Dict[str, Any]:
        """根据用户输入生成策略

        Parameters
        ----------
        user_input : str
            用户自然语言描述。

        Returns
        -------
        dict
            生成结果，结构见模块文档。
        """
        if self.template_manager is None:
            return _error_result("模板管理器不可用")

        if not user_input or not user_input.strip():
            return _error_result("输入不能为空")

        # 1. 解析意图
        intent = parse_intent(user_input, self.llm_client)
        logger.info(f"意图解析: type={intent['strategy_type']}, "
                    f"template={intent['template_id']}, "
                    f"confidence={intent['confidence']:.2f}")

        template_id = intent["template_id"]
        strategy_type = intent["strategy_type"]

        # 2. 验证模板存在
        try:
            template = self.template_manager.get(template_id)
        except KeyError:
            # 尝试按类型找第一个模板
            templates = self.template_manager.list_by_category(strategy_type)
            if not templates:
                return _error_result(f"找不到模板: {template_id}")
            template = templates[0]
            template_id = template.template_id

        # 3. 填充参数
        params = intent.get("params", {}) or {}
        try:
            if template.category == "rule":
                code = self.template_manager.fill_template(
                    template_id, params, fn_name="generated_policy"
                )
            else:
                code = self.template_manager.fill_template(template_id, params)
        except (ValueError, KeyError) as e:
            logger.warning(f"模板填充失败，使用默认参数: {e}")
            try:
                if template.category == "rule":
                    code = self.template_manager.fill_template(
                        template_id, fn_name="generated_policy"
                    )
                else:
                    code = self.template_manager.fill_template(template_id)
                params = {}
            except Exception as e2:
                return _error_result(f"模板填充失败: {e2}")

        # 4. 处理额外条件
        extra_conditions = intent.get("extra_conditions", []) or []
        if extra_conditions and template.category == "rule":
            code = self._apply_extra_conditions(code, extra_conditions, template)

        # 5. 生成策略解释
        explanation = self._generate_explanation(template, params)

        # 6. 构造 config
        config = {
            "template_id": template_id,
            "strategy_type": template.category,
            "params": {**template.default_params(), **params},
            "extra_conditions": extra_conditions,
        }

        return {
            "success": True,
            "strategy_type": template.category,
            "template_id": template_id,
            "code": code,
            "config": config,
            "explanation": explanation,
            "params": config["params"],
            "error": None,
        }

    # ---------------------------------------------------------------------
    # 策略解释生成
    # ---------------------------------------------------------------------
    def _generate_explanation(
        self,
        template: Any,
        params: Dict[str, Any],
    ) -> Dict[str, str]:
        """基于模板元数据生成策略解释

        Parameters
        ----------
        template : StrategyTemplate
            策略模板对象。
        params : dict
            实际使用的参数。

        Returns
        -------
        dict
            解释字典，包含 type / core_logic / entry_condition /
            exit_condition / use_case / risk_note。
        """
        full_params = {**template.default_params(), **params}

        if template.category == "rule":
            entry_condition, exit_condition = _rule_entry_exit(
                template.template_id, full_params
            )
        elif template.category == "grid":
            entry_condition = "价格触及网格下轨时买入"
            exit_condition = "价格触及网格上轨时卖出"
        else:
            entry_condition = "目标 ETF 相对强弱排名上升时调入"
            exit_condition = "目标 ETF 相对强弱排名下降时调出"

        return {
            "type": template.name,
            "core_logic": template.description,
            "entry_condition": entry_condition,
            "exit_condition": exit_condition,
            "use_case": template.use_case or "适用于对应市场环境",
            "risk_note": template.risk_note or "请注意市场风险",
        }

    # ---------------------------------------------------------------------
    # 额外条件应用
    # ---------------------------------------------------------------------
    def _apply_extra_conditions(
        self,
        code: str,
        conditions: List[str],
        template: Any,
    ) -> str:
        """用 LLM 给规则策略代码添加额外条件

        LLM 不可用时直接返回原代码。

        Parameters
        ----------
        code : str
            原始策略代码。
        conditions : list[str]
            额外条件列表。
        template : StrategyTemplate
            策略模板对象。

        Returns
        -------
        str
            修改后的代码。
        """
        if not self.llm_client or not self.llm_client.available:
            logger.info("LLM 不可用，跳过额外条件修改")
            return code

        if not conditions:
            return code

        system_prompt = (
            "你是一个量化策略代码修改专家。用户会给你一段 Python 策略函数代码"
            "和一些额外条件，请在保持函数签名和返回值（0=持有/1=买入/2=卖出）"
            "不变的前提下，将这些条件融入代码中。只输出修改后的完整 Python 代码，"
            "不要包含任何解释或 markdown 标记。\n"
            "观测向量布局（obs 数组索引）：\n"
            "  [0] daily_ret 日收益率\n"
            "  [1] log_ret 对数收益率\n"
            "  [2] ma5_dev MA5 偏离度\n"
            "  [3] ma20_dev MA20 偏离度\n"
            "  [4] rsi_norm RSI 归一化值（0~1）\n"
            "  [5] vol_z 成交量 z-score\n"
            "  [6] range 当日振幅\n"
            "  [7] position 仓位占比\n"
            "  [8] cash 现金占比\n"
        )
        user_prompt = (
            f"原始代码：\n```python\n{code}\n```\n\n"
            f"额外条件：{', '.join(conditions)}\n\n"
            "请输出修改后的完整代码："
        )

        resp = self.llm_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1500,
        )
        if not resp:
            logger.warning("LLM 修改代码失败，保留原代码")
            return code

        # 清理 markdown 代码块
        cleaned = resp.strip()
        if "```python" in cleaned:
            match = re.search(r"```python\s*\n(.*?)\n```", cleaned, re.DOTALL)
            if match:
                cleaned = match.group(1).strip()
        elif cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:python)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        # 语法校验
        try:
            ast.parse(cleaned)
            return cleaned
        except SyntaxError as e:
            logger.warning(f"LLM 生成代码语法错误: {e}，保留原代码")
            return code


def _error_result(msg: str) -> Dict[str, Any]:
    """构造错误结果"""
    return {
        "success": False,
        "strategy_type": "",
        "template_id": "",
        "code": "",
        "config": {},
        "explanation": {},
        "params": {},
        "error": msg,
    }


def _rule_entry_exit(template_id: str, params: Dict[str, Any]) -> tuple:
    """根据模板 ID 生成入场/出场条件描述"""
    if template_id == "ma_cross":
        sp = params.get("short_period", 5)
        lp = params.get("long_period", 20)
        return (
            f"价格站上 MA{sp} 与 MA{lp}（金叉形态），空仓时买入",
            f"价格跌破 MA{sp} 或 MA{lp}（死叉形态），持仓时卖出",
        )
    if template_id == "rsi_oversold_overbought":
        os_ = params.get("oversold", 30)
        ob = params.get("overbought", 70)
        return (
            f"RSI 跌破 {os_}（超卖）时空仓买入",
            f"RSI 涨破 {ob}（超买）时持仓卖出",
        )
    if template_id == "macd_trend":
        return (
            "MACD 金叉（快线向上穿越慢线），趋势转强时买入",
            "MACD 死叉（快线向下穿越慢线），趋势转弱时卖出",
        )
    if template_id == "bollinger_mean_reversion":
        return (
            "价格触及布林带下轨，超卖反弹时买入",
            "价格触及布林带上轨，超买回落时卖出",
        )
    if template_id == "ma_volume_filter":
        return (
            "均线多头排列且成交量放大时买入",
            "均线空头排列或成交量萎缩时卖出",
        )
    if template_id == "momentum_breakout":
        return (
            "价格突破前期高点，动量向上时买入",
            "价格跌破关键支撑，动量向下时卖出",
        )
    if template_id == "atr_trend_following":
        return (
            "价格突破 ATR 通道上轨，趋势确立时买入",
            "价格跌破 ATR 通道下轨，趋势反转时卖出",
        )
    return "满足策略入场条件时买入", "满足策略出场条件时卖出"


# =========================================================================
# 4. 策略验证器
# =========================================================================
class StrategyValidator:
    """策略自动验证器

    提供语法检查、冒烟回测、完整验证与自动修复功能。
    """

    def __init__(self) -> None:
        pass

    # ---------------------------------------------------------------------
    # 语法检查
    # ---------------------------------------------------------------------
    @staticmethod
    def validate_syntax(code: str) -> Dict[str, Any]:
        """检查 Python 代码语法

        Parameters
        ----------
        code : str
            Python 代码字符串。

        Returns
        -------
        dict
            ``{"valid": bool, "error": str or None, "line": int or None}``
        """
        if not code or not code.strip():
            return {"valid": False, "error": "代码为空", "line": None}

        try:
            ast.parse(code)
            return {"valid": True, "error": None, "line": None}
        except SyntaxError as e:
            return {
                "valid": False,
                "error": str(e.msg),
                "line": e.lineno,
            }

    # ---------------------------------------------------------------------
    # 冒烟回测
    # ---------------------------------------------------------------------
    @staticmethod
    def validate_smoke_test(
        code: str,
        strategy_type: str = "rule",
    ) -> Dict[str, Any]:
        """冒烟测试：用合成数据跑一次回测

        Parameters
        ----------
        code : str
            策略代码（规则策略为 Python 代码，网格/轮动为配置字符串）。
        strategy_type : str
            策略类型：rule / grid / rotation。

        Returns
        -------
        dict
            ``{"passed": bool, "error": str or None, "metrics": dict or None}``
        """
        if strategy_type == "rule":
            return _smoke_test_rule(code)
        elif strategy_type == "grid":
            return _smoke_test_grid(code)
        elif strategy_type == "rotation":
            return _smoke_test_rotation(code)
        else:
            return {"passed": False, "error": f"未知策略类型: {strategy_type}", "metrics": None}

    # ---------------------------------------------------------------------
    # 完整验证
    # ---------------------------------------------------------------------
    @staticmethod
    def validate_full(
        code: str,
        strategy_type: str = "rule",
    ) -> Dict[str, Any]:
        """完整验证：语法检查 + 冒烟测试

        Parameters
        ----------
        code : str
            策略代码。
        strategy_type : str
            策略类型。

        Returns
        -------
        dict
            包含 syntax 和 smoke_test 两个子结果，以及总体 passed。
        """
        syntax_result = StrategyValidator.validate_syntax(code)
        if not syntax_result["valid"]:
            return {
                "passed": False,
                "syntax": syntax_result,
                "smoke_test": {"passed": False, "error": "语法检查未通过", "metrics": None},
            }

        smoke_result = StrategyValidator.validate_smoke_test(code, strategy_type)
        return {
            "passed": smoke_result["passed"],
            "syntax": syntax_result,
            "smoke_test": smoke_result,
        }

    # ---------------------------------------------------------------------
    # 自动修复
    # ---------------------------------------------------------------------
    @staticmethod
    def auto_fix(
        generator: StrategyGenerator,
        code: str,
        error: str,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """自动修复：将错误信息传给 LLM 请求修复，最多重试 max_retries 次

        Parameters
        ----------
        generator : StrategyGenerator
            策略生成器（用于获取 LLM 客户端）。
        code : str
            有问题的代码。
        error : str
            错误信息。
        max_retries : int
            最大重试次数（默认 3）。

        Returns
        -------
        dict
            ``{"success": bool, "code": str, "attempts": int, "final_error": str or None}``
        """
        if not generator.llm_client or not generator.llm_client.available:
            return {
                "success": False,
                "code": code,
                "attempts": 0,
                "final_error": "LLM 不可用，无法自动修复",
            }

        current_code = code
        current_error = error
        attempts = 0

        for i in range(max_retries):
            attempts = i + 1
            fixed = _ask_llm_to_fix(generator.llm_client, current_code, current_error)
            if not fixed:
                current_error = "LLM 返回为空"
                continue

            # 语法检查
            syntax = StrategyValidator.validate_syntax(fixed)
            if not syntax["valid"]:
                current_error = f"语法错误: {syntax['error']} (第{syntax['line']}行)"
                current_code = fixed
                continue

            # 冒烟测试
            smoke = StrategyValidator.validate_smoke_test(fixed, "rule")
            if not smoke["passed"]:
                current_error = smoke["error"] or "冒烟测试失败"
                current_code = fixed
                continue

            # 修复成功
            return {
                "success": True,
                "code": fixed,
                "attempts": attempts,
                "final_error": None,
            }

        return {
            "success": False,
            "code": current_code,
            "attempts": attempts,
            "final_error": current_error,
        }


def _ask_llm_to_fix(llm_client: LLMClient, code: str, error: str) -> str:
    """请求 LLM 修复代码"""
    system_prompt = (
        "你是一个量化策略代码修复专家。请修复给定 Python 代码中的错误，"
        "保持函数签名和返回值（0=持有/1=买入/2=卖出）不变。"
        "只输出修复后的完整 Python 代码，不要包含任何解释或 markdown 标记。"
    )
    user_prompt = (
        f"代码：\n```python\n{code}\n```\n\n"
        f"错误信息：{error}\n\n"
        "请输出修复后的完整代码："
    )

    resp = llm_client.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=1500,
    )
    if not resp:
        return ""

    # 清理 markdown
    cleaned = resp.strip()
    if "```python" in cleaned:
        match = re.search(r"```python\s*\n(.*?)\n```", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
    elif cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:python)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    return cleaned


def _smoke_test_rule(code: str) -> Dict[str, Any]:
    """规则策略冒烟测试"""
    # 语法检查
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {"passed": False, "error": f"语法错误: {e.msg}", "metrics": None}

    # 执行代码获取策略函数
    namespace: Dict[str, Any] = {}
    try:
        exec(code, namespace)
    except Exception as e:
        return {"passed": False, "error": f"代码执行失败: {e}", "metrics": None}

    # 找到策略函数
    policy_fn = None
    for name, obj in namespace.items():
        if callable(obj) and not name.startswith("_") and name != "np":
            policy_fn = obj
            break

    if policy_fn is None:
        return {"passed": False, "error": "未找到可调用的策略函数", "metrics": None}

    # 用合成数据跑回测
    try:
        from agents.env import make_synthetic_df
        from strategies.backtest import run_backtest

        df = make_synthetic_df(n=200, seed=42)
        metrics = run_backtest(df, policy_fn, window=1, seed=42)
        return {"passed": True, "error": None, "metrics": metrics}
    except ImportError as e:
        return {"passed": False, "error": f"缺少依赖: {e}", "metrics": None}
    except Exception as e:
        return {"passed": False, "error": f"回测异常: {e}", "metrics": None}


def _smoke_test_grid(code: str) -> Dict[str, Any]:
    """网格策略冒烟测试（验证配置合法性）"""
    try:
        config = eval(code)  # noqa: S307
        if not isinstance(config, dict):
            return {"passed": False, "error": "配置不是字典", "metrics": None}

        required = ["upper_price", "lower_price", "grid_count"]
        missing = [k for k in required if k not in config]
        if missing:
            return {
                "passed": False,
                "error": f"缺少必要字段: {missing}",
                "metrics": None,
            }

        upper = float(config["upper_price"])
        lower = float(config["lower_price"])
        count = int(config["grid_count"])

        if upper <= lower:
            return {"passed": False, "error": "上轨价格必须大于下轨价格", "metrics": None}
        if count < 2:
            return {"passed": False, "error": "网格数量至少为 2", "metrics": None}

        return {
            "passed": True,
            "error": None,
            "metrics": {
                "upper_price": upper,
                "lower_price": lower,
                "grid_count": count,
                "grid_step": (upper - lower) / count,
            },
        }
    except Exception as e:
        return {"passed": False, "error": f"配置解析失败: {e}", "metrics": None}


def _smoke_test_rotation(code: str) -> Dict[str, Any]:
    """轮动策略冒烟测试（验证配置合法性）"""
    try:
        config = eval(code)  # noqa: S307
        if not isinstance(config, dict):
            return {"passed": False, "error": "配置不是字典", "metrics": None}

        etf_list = config.get("etf_list", [])
        if not isinstance(etf_list, list) or len(etf_list) < 2:
            return {
                "passed": False,
                "error": "轮动策略至少需要 2 只 ETF",
                "metrics": None,
            }

        lookback = config.get("lookback", 20)
        if not isinstance(lookback, int) or lookback < 2:
            return {"passed": False, "error": "lookback 必须为 >= 2 的整数", "metrics": None}

        return {
            "passed": True,
            "error": None,
            "metrics": {
                "n_etfs": len(etf_list),
                "lookback": lookback,
                "rebalance_freq": config.get("rebalance_freq", "weekly"),
            },
        }
    except Exception as e:
        return {"passed": False, "error": f"配置解析失败: {e}", "metrics": None}


# =========================================================================
# 5. 多轮对话管理
# =========================================================================
class ConversationManager:
    """多轮对话管理器

    管理与用户的多轮策略生成对话，支持生成新策略、调整参数、
    增加/删除条件、查看当前策略、回退版本等操作。

    Parameters
    ----------
    generator : StrategyGenerator
        策略生成器实例。
    validator : StrategyValidator
        策略验证器实例。
    """

    def __init__(
        self,
        generator: Optional[StrategyGenerator] = None,
        validator: Optional[StrategyValidator] = None,
    ) -> None:
        self.generator = generator or StrategyGenerator()
        self.validator = validator or StrategyValidator()

        # 状态
        self.current_strategy: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.versions: List[Dict[str, Any]] = []

    # ---------------------------------------------------------------------
    # 主入口
    # ---------------------------------------------------------------------
    def send_message(self, user_input: str) -> Dict[str, Any]:
        """处理用户消息，返回回复

        Parameters
        ----------
        user_input : str
            用户输入文本。

        Returns
        -------
        dict
            回复结果，包含 reply（文本）、strategy（当前策略快照）等。
        """
        if not user_input or not user_input.strip():
            return _empty_reply("请输入您的策略需求")

        # 检测动作
        action = self._detect_action(user_input)
        logger.info(f"对话动作检测: {action}")

        result: Dict[str, Any]

        if action == "show":
            result = self._handle_show()
        elif action == "undo":
            result = self._handle_undo()
        elif action == "new" or self.current_strategy is None:
            result = self._handle_new(user_input)
        elif action == "adjust_param":
            result = self._handle_adjust_param(user_input)
        elif action == "add_condition":
            result = self._handle_add_condition(user_input)
        elif action == "remove_condition":
            result = self._handle_remove_condition(user_input)
        else:
            # 默认：当作新策略生成
            result = self._handle_new(user_input)

        # 记录历史
        self.history.append({
            "role": "user",
            "content": user_input,
            "strategy_snapshot": copy.deepcopy(self.current_strategy),
        })
        self.history.append({
            "role": "assistant",
            "content": result.get("reply", ""),
            "strategy_snapshot": copy.deepcopy(self.current_strategy),
        })

        return result

    # ---------------------------------------------------------------------
    # 动作检测
    # ---------------------------------------------------------------------
    @staticmethod
    def _detect_action(user_input: str) -> str:
        """判断用户意图动作

        Parameters
        ----------
        user_input : str
            用户输入。

        Returns
        -------
        str
            动作类型：new / adjust_param / add_condition /
            remove_condition / show / undo。
        """
        text = user_input.strip()
        text_lower = text.lower()

        # 查看当前策略
        if re.search(r"(查看|显示|展示|当前|看看|show|current)", text_lower):
            if "策略" in text or "参数" in text or "当前" in text or "show" in text_lower:
                return "show"

        # 回退 / 撤销
        if re.search(r"(回退|撤销|撤回|上一版|回滚|undo|rollback)", text_lower):
            return "undo"

        # 新策略
        if re.search(r"(新策略|重新生成|换一个|新的|new)", text_lower):
            return "new"

        # 删除条件
        if re.search(r"(删除|去掉|移除|移除|remove|delete)", text_lower):
            if "条件" in text or "过滤" in text:
                return "remove_condition"

        # 增加条件
        if re.search(r"(加上|添加|增加|加入|add|加上.*条件)", text_lower):
            return "add_condition"

        # 调整参数（包含数字修改、改成、设为等关键词）
        if re.search(r"(改成|改为|设为|调整|修改|改成|change|adjust|set to)", text_lower):
            return "adjust_param"
        # 形如 "RSI 改成 25/75" 或 "把参数改成..."
        if re.search(r"\d+\s*/\s*\d+", text) and ("rsi" in text_lower or "均线" in text):
            return "adjust_param"

        # 默认：如果已有策略，当作调整参数尝试
        return "new"

    # ---------------------------------------------------------------------
    # 各动作处理
    # ---------------------------------------------------------------------
    def _handle_new(self, user_input: str) -> Dict[str, Any]:
        """生成新策略"""
        result = self.generator.generate(user_input)
        if not result.get("success"):
            return {
                "action": "new",
                "reply": f"生成失败：{result.get('error', '未知错误')}",
                "strategy": None,
            }

        self.current_strategy = result
        self.versions.append(copy.deepcopy(result))

        reply = self._format_strategy_reply(result)
        return {
            "action": "new",
            "reply": reply,
            "strategy": result,
        }

    def _handle_adjust_param(self, user_input: str) -> Dict[str, Any]:
        """调整参数"""
        if self.current_strategy is None:
            return self._handle_new(user_input)

        current_params = self.current_strategy.get("params", {}) or {}
        template_id = self.current_strategy.get("template_id", "")
        strategy_type = self.current_strategy.get("strategy_type", "rule")

        new_params = self._apply_param_adjust(current_params, user_input, template_id)

        if not new_params:
            return {
                "action": "adjust_param",
                "reply": "未能识别要调整的参数，请明确说明要修改的参数名和新值（如'把 RSI 超卖改成 25'）",
                "strategy": self.current_strategy,
            }

        # 重新生成
        try:
            if strategy_type == "rule":
                code = self.generator.template_manager.fill_template(
                    template_id, new_params, fn_name="generated_policy"
                )
            else:
                code = self.generator.template_manager.fill_template(template_id, new_params)
        except Exception as e:
            return {
                "action": "adjust_param",
                "reply": f"参数调整失败：{e}",
                "strategy": self.current_strategy,
            }

        # 更新策略
        template = self.generator.template_manager.get(template_id)
        explanation = self.generator._generate_explanation(template, new_params)

        new_strategy = {
            "success": True,
            "strategy_type": strategy_type,
            "template_id": template_id,
            "code": code,
            "config": {
                "template_id": template_id,
                "strategy_type": strategy_type,
                "params": {**template.default_params(), **new_params},
                "extra_conditions": self.current_strategy.get("config", {}).get("extra_conditions", []),
            },
            "explanation": explanation,
            "params": {**template.default_params(), **new_params},
            "error": None,
        }

        self.current_strategy = new_strategy
        self.versions.append(copy.deepcopy(new_strategy))

        changed = {k: v for k, v in new_params.items() if current_params.get(k) != v}
        reply = (
            f"✅ 参数已调整\n"
            f"修改的参数：{_format_params(changed)}\n"
            f"\n当前策略：{template.name}\n"
            f"入场：{explanation['entry_condition']}\n"
            f"出场：{explanation['exit_condition']}"
        )
        return {
            "action": "adjust_param",
            "reply": reply,
            "strategy": new_strategy,
        }

    def _handle_add_condition(self, user_input: str) -> Dict[str, Any]:
        """增加条件"""
        if self.current_strategy is None:
            return self._handle_new(user_input)

        if self.current_strategy.get("strategy_type") != "rule":
            return {
                "action": "add_condition",
                "reply": "当前仅支持为规则策略添加额外条件",
                "strategy": self.current_strategy,
            }

        # 提取条件
        condition = re.sub(
            r"^(加上|添加|增加|加入|请加上|请添加|请增加)\s*",
            "",
            user_input.strip(),
        )
        condition = re.sub(r"\s*条件$", "", condition).strip()
        if not condition:
            return {
                "action": "add_condition",
                "reply": "请说明要添加的具体条件",
                "strategy": self.current_strategy,
            }

        code = self.current_strategy["code"]
        template = self.generator.template_manager.get(
            self.current_strategy["template_id"]
        )
        new_code = self.generator._apply_extra_conditions(
            code, [condition], template
        )

        # 语法检查
        syntax = self.validator.validate_syntax(new_code)
        if not syntax["valid"]:
            return {
                "action": "add_condition",
                "reply": f"添加条件后代码有语法错误：{syntax['error']}，已保留原策略",
                "strategy": self.current_strategy,
            }

        # 更新策略
        new_strategy = copy.deepcopy(self.current_strategy)
        new_strategy["code"] = new_code
        extra = new_strategy.get("config", {}).get("extra_conditions", [])
        extra.append(condition)
        new_strategy["config"]["extra_conditions"] = extra

        self.current_strategy = new_strategy
        self.versions.append(copy.deepcopy(new_strategy))

        reply = (
            f"✅ 已添加条件：{condition}\n"
            f"当前条件列表：{', '.join(extra) if extra else '无'}"
        )
        return {
            "action": "add_condition",
            "reply": reply,
            "strategy": new_strategy,
        }

    def _handle_remove_condition(self, user_input: str) -> Dict[str, Any]:
        """删除条件"""
        if self.current_strategy is None:
            return {
                "action": "remove_condition",
                "reply": "当前没有策略，请先生成一个策略",
                "strategy": None,
            }

        extra = self.current_strategy.get("config", {}).get("extra_conditions", [])
        if not extra:
            return {
                "action": "remove_condition",
                "reply": "当前策略没有额外条件可删除",
                "strategy": self.current_strategy,
            }

        # 简单处理：删除最后一个条件
        removed = extra.pop()
        new_strategy = copy.deepcopy(self.current_strategy)
        new_strategy["config"]["extra_conditions"] = extra

        # 重新生成代码（去掉 LLM 修改的条件，回退到模板原始代码 + 剩余条件）
        template_id = self.current_strategy["template_id"]
        params = self.current_strategy.get("params", {})
        try:
            base_code = self.generator.template_manager.fill_template(
                template_id, params, fn_name="generated_policy"
            )
            template = self.generator.template_manager.get(template_id)
            if extra:
                base_code = self.generator._apply_extra_conditions(
                    base_code, extra, template
                )
            new_strategy["code"] = base_code
        except Exception:
            pass

        self.current_strategy = new_strategy
        self.versions.append(copy.deepcopy(new_strategy))

        reply = (
            f"✅ 已移除条件：{removed}\n"
            f"剩余条件：{', '.join(extra) if extra else '无'}"
        )
        return {
            "action": "remove_condition",
            "reply": reply,
            "strategy": new_strategy,
        }

    def _handle_show(self) -> Dict[str, Any]:
        """查看当前策略"""
        if self.current_strategy is None:
            return {
                "action": "show",
                "reply": "当前还没有生成策略，请描述您想要的策略",
                "strategy": None,
            }

        reply = self._format_strategy_reply(self.current_strategy)
        return {
            "action": "show",
            "reply": reply,
            "strategy": self.current_strategy,
        }

    def _handle_undo(self) -> Dict[str, Any]:
        """回退到上一版本"""
        if len(self.versions) <= 1:
            return {
                "action": "undo",
                "reply": "没有可回退的历史版本",
                "strategy": self.current_strategy,
            }

        # 移除当前版本，回到上一个
        self.versions.pop()
        self.current_strategy = copy.deepcopy(self.versions[-1])

        reply = (
            f"⏪ 已回退到上一版本（共 {len(self.versions)} 个版本）\n"
            f"当前策略：{self.current_strategy.get('template_id', '')}"
        )
        return {
            "action": "undo",
            "reply": reply,
            "strategy": self.current_strategy,
        }

    # ---------------------------------------------------------------------
    # 工具方法
    # ---------------------------------------------------------------------
    def rollback(self, version_index: int = -1) -> Dict[str, Any]:
        """回退到指定版本

        Parameters
        ----------
        version_index : int
            版本索引（支持负数，-1 表示上一版本）。

        Returns
        -------
        dict
            回退结果。
        """
        if not self.versions:
            return {"success": False, "error": "没有历史版本"}

        try:
            target = self.versions[version_index]
        except IndexError:
            return {"success": False, "error": f"版本索引 {version_index} 越界"}

        self.current_strategy = copy.deepcopy(target)
        return {
            "success": True,
            "strategy": self.current_strategy,
            "version_index": version_index,
            "total_versions": len(self.versions),
        }

    @staticmethod
    def _apply_param_adjust(
        current_params: Dict[str, Any],
        user_input: str,
        template_id: str = "",
    ) -> Dict[str, Any]:
        """从用户输入中提取参数调整

        Parameters
        ----------
        current_params : dict
            当前参数字典。
        user_input : str
            用户输入。
        template_id : str
            模板 ID（用于参数名推断）。

        Returns
        -------
        dict
            调整后的参数字典（仅包含修改的参数）。
        """
        text = user_input.strip()
        text_lower = text.lower()
        adjusted: Dict[str, Any] = {}

        # 匹配 "X 改成 Y" / "X 设为 Y" 模式
        patterns = [
            r"(?:把|将)?\s*(\w+)\s*(?:改成|改为|设为|调整为|调到|改成)\s*(\d+(?:\.\d+)?)",
            r"(?:把|将)?\s*(\w+)\s*[:=]\s*(\d+(?:\.\d+)?)",
        ]
        for pat in patterns:
            matches = re.findall(pat, text)
            for param_name, value in matches:
                param_key = _map_param_name(param_name, template_id)
                if param_key and param_key in current_params:
                    try:
                        val = float(value)
                        if isinstance(current_params[param_key], int):
                            val = int(val)
                        adjusted[param_key] = val
                    except ValueError:
                        pass

        # 匹配 "25/75" 形式（RSI 超卖/超买 或 短/长均线）
        ratio_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
        if ratio_match:
            v1 = float(ratio_match.group(1))
            v2 = float(ratio_match.group(2))
            if "rsi" in text_lower or template_id == "rsi_oversold_overbought":
                adjusted["oversold"] = v1
                adjusted["overbought"] = v2
            elif "均线" in text or "ma" in text_lower or template_id == "ma_cross":
                adjusted["short_period"] = int(v1)
                adjusted["long_period"] = int(v2)

        return adjusted

    @staticmethod
    def _format_strategy_reply(strategy: Dict[str, Any]) -> str:
        """格式化策略回复文本"""
        exp = strategy.get("explanation", {})
        params = strategy.get("params", {})
        extra = strategy.get("config", {}).get("extra_conditions", [])

        lines = [
            f"📊 **{exp.get('type', strategy.get('template_id', ''))}**",
            f"",
            f"**核心逻辑**：{exp.get('core_logic', '')}",
            f"",
            f"**入场条件**：{exp.get('entry_condition', '')}",
            f"**出场条件**：{exp.get('exit_condition', '')}",
            f"",
            f"**参数**：{_format_params(params)}",
        ]
        if extra:
            lines.append(f"**额外条件**：{', '.join(extra)}")
        lines.extend([
            f"",
            f"**适用场景**：{exp.get('use_case', '')}",
            f"**风险提示**：{exp.get('risk_note', '')}",
        ])
        return "\n".join(lines)


def _map_param_name(name: str, template_id: str) -> Optional[str]:
    """将用户说的参数名映射到模板参数名"""
    name_lower = name.lower().strip()
    mapping = {
        "rsi": "oversold",
        "超卖": "oversold",
        "超买": "overbought",
        "短周期": "short_period",
        "长周期": "long_period",
        "短期": "short_period",
        "长期": "long_period",
        "短均线": "short_period",
        "长均线": "long_period",
        "周期": "period",
        "阈值": "threshold",
        "上轨": "upper_price",
        "下轨": "lower_price",
        "网格数": "grid_count",
    }
    if name_lower in mapping:
        return mapping[name_lower]

    # 直接匹配模板参数名
    if template_id == "rsi_oversold_overbought":
        if "超卖" in name or "oversold" in name_lower:
            return "oversold"
        if "超买" in name or "overbought" in name_lower:
            return "overbought"

    if template_id == "ma_cross":
        if "短" in name or "short" in name_lower:
            return "short_period"
        if "长" in name or "long" in name_lower:
            return "long_period"

    return name_lower if len(name_lower) > 1 else None


def _format_params(params: Dict[str, Any]) -> str:
    """格式化参数字典为可读字符串"""
    if not params:
        return "无"
    parts = [f"{k}={v}" for k, v in params.items()]
    return ", ".join(parts)


def _empty_reply(msg: str) -> Dict[str, Any]:
    """空回复"""
    return {
        "action": "unknown",
        "reply": msg,
        "strategy": None,
    }


# =========================================================================
# 6. 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    import os
    import sys

    # 确保项目根目录在 sys.path
    _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    log = logging.getLogger("ai_strategy_generator_test")

    # ------------------------------------------------------------------
    # 测试 1：LLMClient（未配置时的优雅降级）
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("测试 1：LLMClient 优雅降级")
    client = LLMClient(api_key="", base_url="https://api.deepseek.com/v1")
    assert not client.available, "无 API Key 时应不可用"
    resp = client.chat([{"role": "user", "content": "你好"}])
    assert resp == "", "不可用时应返回空字符串"
    log.info("  ✓ LLM 未配置时优雅降级")

    # ------------------------------------------------------------------
    # 测试 2：意图解析（关键词 fallback）
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("测试 2：意图解析（关键词 fallback）")

    intent1 = parse_intent("帮我生成一个 MA 金叉死叉策略", llm_client=client)
    log.info(f"  MA金叉: type={intent1['strategy_type']}, "
             f"template={intent1['template_id']}, "
             f"confidence={intent1['confidence']:.2f}")
    assert intent1["template_id"] == "ma_cross"
    assert intent1["strategy_type"] == "rule"

    intent2 = parse_intent("RSI 超买超卖，超卖 30 超买 70", llm_client=client)
    log.info(f"  RSI: type={intent2['strategy_type']}, "
             f"template={intent2['template_id']}, "
             f"params={intent2['params']}")
    assert intent2["template_id"] == "rsi_oversold_overbought"

    intent3 = parse_intent("我要一个网格交易策略", llm_client=client)
    log.info(f"  网格: type={intent3['strategy_type']}, "
             f"template={intent3['template_id']}")
    assert intent3["strategy_type"] == "grid"

    intent4 = parse_intent("ETF 轮动策略", llm_client=client)
    log.info(f"  轮动: type={intent4['strategy_type']}, "
             f"template={intent4['template_id']}")
    assert intent4["strategy_type"] == "rotation"

    log.info("  ✓ 意图解析（关键词 fallback）通过")

    # ------------------------------------------------------------------
    # 测试 3：StrategyGenerator 模板匹配与参数填充
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("测试 3：策略生成器（模板匹配 + 参数填充）")

    generator = StrategyGenerator(llm_client=client)
    result = generator.generate("MA 金叉死叉策略，短周期 10，长周期 30")
    assert result["success"], f"生成失败: {result.get('error')}"
    assert result["template_id"] == "ma_cross"
    assert result["strategy_type"] == "rule"
    assert "generated_policy" in result["code"]
    log.info(f"  生成成功: {result['template_id']}")
    log.info(f"  参数: {result['params']}")
    log.info(f"  解释 - 入场: {result['explanation']['entry_condition']}")
    log.info(f"  解释 - 出场: {result['explanation']['exit_condition']}")

    # RSI 策略
    result_rsi = generator.generate("RSI 超买超卖策略")
    assert result_rsi["success"]
    assert result_rsi["template_id"] == "rsi_oversold_overbought"
    log.info(f"  RSI 策略生成成功")

    log.info("  ✓ 策略生成器通过")

    # ------------------------------------------------------------------
    # 测试 4：StrategyValidator 语法验证
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("测试 4：策略验证器 - 语法检查")

    validator = StrategyValidator()

    # 合法代码
    valid_code = result["code"]
    syntax_ok = validator.validate_syntax(valid_code)
    assert syntax_ok["valid"], f"合法代码应通过语法检查: {syntax_ok['error']}"
    log.info(f"  合法代码语法检查通过")

    # 非法代码
    invalid_code = "def foo(:\n    return 1"
    syntax_bad = validator.validate_syntax(invalid_code)
    assert not syntax_bad["valid"]
    assert syntax_bad["line"] is not None
    log.info(f"  非法代码语法检查正确拦截: {syntax_bad['error']} (第{syntax_bad['line']}行)")

    log.info("  ✓ 语法验证通过")

    # ------------------------------------------------------------------
    # 测试 5：StrategyValidator 冒烟回测
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("测试 5：策略验证器 - 冒烟回测")

    smoke = validator.validate_smoke_test(valid_code, "rule")
    assert smoke["passed"], f"冒烟测试失败: {smoke['error']}"
    metrics = smoke["metrics"] or {}
    log.info(f"  回测通过: 总收益={metrics.get('total_return', 0):+.2%}, "
             f"夏普={metrics.get('sharpe', 0):.3f}, "
             f"交易次数={metrics.get('n_trades', 0)}")

    # 网格策略冒烟测试
    grid_result = generator.generate("网格策略")
    if grid_result["success"]:
        grid_smoke = validator.validate_smoke_test(grid_result["code"], "grid")
        log.info(f"  网格配置验证: passed={grid_smoke['passed']}, "
                 f"error={grid_smoke['error']}")

    log.info("  ✓ 冒烟回测通过")

    # ------------------------------------------------------------------
    # 测试 6：完整验证
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("测试 6：完整验证（语法 + 冒烟）")

    full = validator.validate_full(valid_code, "rule")
    assert full["passed"]
    log.info(f"  完整验证通过")

    log.info("  ✓ 完整验证通过")

    # ------------------------------------------------------------------
    # 测试 7：ConversationManager 基本流程
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("测试 7：多轮对话管理")

    conv = ConversationManager(generator=generator, validator=validator)

    # 第一轮：生成新策略
    r1 = conv.send_message("帮我做一个 RSI 超买超卖策略")
    assert r1["strategy"] is not None
    assert r1["action"] == "new"
    log.info(f"  第1轮（生成）: {r1['action']}, template={r1['strategy']['template_id']}")

    # 第二轮：调整参数
    r2 = conv.send_message("把超卖改成 25，超买改成 75")
    assert r2["action"] == "adjust_param"
    params2 = r2["strategy"]["params"]
    assert params2["oversold"] == 25.0
    assert params2["overbought"] == 75.0
    log.info(f"  第2轮（调参）: oversold={params2['oversold']}, overbought={params2['overbought']}")

    # 第三轮：查看当前策略
    r3 = conv.send_message("查看当前策略")
    assert r3["action"] == "show"
    assert r3["strategy"] is not None
    log.info(f"  第3轮（查看）: {r3['action']}")

    # 第四轮：回退
    r4 = conv.send_message("回退到上一版本")
    assert r4["action"] == "undo"
    log.info(f"  第4轮（回退）: 剩余版本数={len(conv.versions)}")

    # 第五轮：用 25/75 形式调参
    r5 = conv.send_message("RSI 改成 20/80")
    assert r5["action"] == "adjust_param"
    params5 = r5["strategy"]["params"]
    assert params5["oversold"] == 20.0
    assert params5["overbought"] == 80.0
    log.info(f"  第5轮（20/80调参）: oversold={params5['oversold']}, overbought={params5['overbought']}")

    log.info("  ✓ 多轮对话管理通过")

    # ------------------------------------------------------------------
    # 总结
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info("🎉 ai_strategy_generator.py 冒烟测试全部通过！")
    log.info(f"  测试项：LLM 降级、意图解析、策略生成、语法验证、"
             f"冒烟回测、完整验证、多轮对话")
