"""ETF 行情数据加载模块

封装 `ETFDataProvider` 类，统一对接 Akshare / Tushare 双数据源，
并集成 Redis 缓存以降低实时数据接口的调用频率。

设计要点
--------
1. **多数据源**：默认使用 Akshare（免 Token），可平滑切换至 Tushare。
2. **Redis 缓存**：实时数据 TTL=10s，历史数据 TTL=12h；Redis 不可用时自动降级。
3. **技术指标**：优先使用 TA-Lib；若未安装则回退到 pandas/numpy 实现，保证开箱即用。
4. **可扩展性**：新增数据源只需继承并实现 `_realtime_via_xxx` / `_history_via_xxx` 两个钩子。
5. **代码规范化**：自动剥离 `sh/sz` 前缀，统一内部使用纯数字代码。

主要接口
--------
- :meth:`ETFDataProvider.get_realtime_data`  获取 ETF 实时行情
- :meth:`ETFDataProvider.get_history_data`   获取历史 K 线并计算 MA5/MA20/RSI
"""
import io
import os
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union

import numpy as np
import pandas as pd

# ===== 第三方依赖：懒加载，缺失时给出清晰提示 =====
try:
    import akshare as ak
    _HAS_AKSHARE = True
except ImportError:
    _HAS_AKSHARE = False

try:
    import tushare as ts
    _HAS_TUSHARE = True
except ImportError:
    _HAS_TUSHARE = False

try:
    import talib
    _HAS_TALIB = True
except ImportError:
    _HAS_TALIB = False

try:
    import redis
    _HAS_REDIS = True
except ImportError:
    _HAS_REDIS = False


logger = logging.getLogger(__name__)

T = TypeVar("T")


class ETFDataProvider:
    """ETF 行情数据提供者

    Parameters
    ----------
    data_source : str
        数据源，``akshare`` 或 ``tushare``。
    tushare_token : str, optional
        Tushare Pro Token，使用 tushare 时必填。
    redis_url : str, optional
        Redis 连接 URL，例如 ``redis://localhost:6379/0``。
    use_cache : bool, default True
        是否启用 Redis 缓存。Redis 不可用时会自动降级为无缓存模式。
    realtime_ttl : int, default 10
        实时数据缓存有效期（秒）。
    history_ttl : int, default 43200
        历史数据缓存有效期（秒），默认 12 小时。

    Examples
    --------
    >>> provider = ETFDataProvider()  # 默认 akshare + 本地 redis
    >>> rt = provider.get_realtime_data("510300")
    >>> df = provider.get_history_data("510300", start_date="2024-01-01")
    """

    def __init__(self,
                 data_source: str = "akshare",
                 tushare_token: Optional[str] = None,
                 redis_url: Optional[str] = None,
                 use_cache: bool = True,
                 realtime_ttl: int = 10,
                 history_ttl: int = 12 * 3600):
        self.data_source: str = data_source.lower()
        self.tushare_token: Optional[str] = tushare_token or os.getenv("TUSHARE_TOKEN")
        self.realtime_ttl: int = realtime_ttl
        self.history_ttl: int = history_ttl
        self._ts_pro = None
        self._redis_client = None

        # ---------- 1. 初始化数据源 ----------
        if self.data_source == "tushare":
            if not _HAS_TUSHARE:
                raise ImportError("未安装 tushare，请执行: pip install tushare")
            if not self.tushare_token:
                raise ValueError(
                    "使用 Tushare 需提供 tushare_token 参数，"
                    "或在环境变量 TUSHARE_TOKEN 中配置"
                )
            ts.set_token(self.tushare_token)
            self._ts_pro = ts.pro_api()
            logger.info("数据源: Tushare Pro")
        elif self.data_source == "akshare":
            if not _HAS_AKSHARE:
                raise ImportError("未安装 akshare，请执行: pip install akshare")
            logger.info("数据源: Akshare")
        else:
            raise ValueError(f"不支持的数据源: {data_source}（可选: akshare / tushare）")

        # ---------- 2. 初始化 Redis 缓存 ----------
        self.use_cache: bool = use_cache and _HAS_REDIS
        if self.use_cache:
            url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
            try:
                self._redis_client = redis.Redis.from_url(url, decode_responses=True)
                self._redis_client.ping()
                logger.info(f"Redis 已连接: {url}")
            except Exception as e:
                logger.warning(f"Redis 连接失败，降级为无缓存模式: {e}")
                self.use_cache = False
        elif use_cache and not _HAS_REDIS:
            logger.warning("未安装 redis，已降级为无缓存模式（pip install redis）")

        # ---------- 3. 本地 CSV 缓存目录（数据源失败时的兜底） ----------
        self._local_cache_dir: str = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "cache"
        )
        os.makedirs(self._local_cache_dir, exist_ok=True)

    # =====================================================================
    # 缓存辅助
    # =====================================================================
    def _cache_get(self, key: str) -> Optional[str]:
        if not self.use_cache:
            return None
        try:
            return self._redis_client.get(key)
        except Exception as e:
            logger.warning(f"Redis 读取失败: {e}")
            return None

    def _cache_set(self, key: str, value: str, ttl: int) -> None:
        if not self.use_cache:
            return
        try:
            self._redis_client.setex(key, ttl, value)
        except Exception as e:
            logger.warning(f"Redis 写入失败: {e}")

    @staticmethod
    def _slice_by_range(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
        """按日期区间裁剪历史数据（用于全量缓存复用）"""
        if df is None or df.empty or "date" not in df.columns:
            return df if df is not None else pd.DataFrame()
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        mask = (df["date"] >= start) & (df["date"] <= end)
        return df[mask].sort_values("date").reset_index(drop=True)

    # =====================================================================
    # 网络重试（应对东财/Tushare 限流、瞬时断连）
    # =====================================================================
    def _retry_network(self, func: Callable[[], T], max_attempts: int = 3,
                       base_delay: float = 2.0) -> T:
        """对网络调用做指数退避重试

        东财（Akshare）与 Tushare 在连续高频请求时常见 ``RemoteDisconnected``
        / 连接被对端关闭，本方法在失败时按 ``base_delay * 2^(n-1)`` 退避重试。

        Parameters
        ----------
        func : callable
            无参可调用对象，返回数据或抛异常。
        max_attempts : int, default 3
            最大尝试次数（含首次）。
        base_delay : float, default 2.0
            首次重试前等待秒数，后续指数翻倍。
        """
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                return func()
            except Exception as e:
                last_exc = e
                if attempt >= max_attempts:
                    break
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    f"网络调用第 {attempt}/{max_attempts} 次失败: {type(e).__name__}: {e}，"
                    f"{delay:.0f}s 后重试"
                )
                time.sleep(delay)
        # 全部失败，抛出最后一次异常
        assert last_exc is not None
        raise last_exc

    # =====================================================================
    # 代码规范化
    # =====================================================================
    @staticmethod
    def _normalize_etf_code(code: str) -> str:
        """规范化 ETF 代码：剥离前缀，统一为纯数字小写字符串

        Examples
        --------
        >>> ETFDataProvider._normalize_etf_code("SH510300")
        '510300'
        >>> ETFDataProvider._normalize_etf_code("510300.SH")
        '510300'
        """
        c = str(code).strip().lower()
        for prefix in ("sh.", "sz.", "sh", "sz", "bj", "."):
            if c.startswith(prefix):
                c = c[len(prefix):]
        # 去除可能的后缀
        for suffix in (".sh", ".sz", ".bj"):
            if c.endswith(suffix):
                c = c[: -len(suffix)]
        return c

    @staticmethod
    def _to_tushare_code(code: str) -> str:
        """纯数字代码 -> Tushare 格式（510300 -> 510300.SH）"""
        if code.startswith(("5", "6", "9")):
            return f"{code}.SH"
        return f"{code}.SZ"

    # =====================================================================
    # 公开接口：实时行情
    # =====================================================================
    def get_realtime_data(self, code: str) -> Dict[str, Any]:
        """获取指定 ETF 的实时行情

        Parameters
        ----------
        code : str
            ETF 代码，例如 ``510300``（沪深300ETF）、``159915``（创业板ETF）。

        Returns
        -------
        dict
            字段：``code, name, price, open, high, low, pre_close,
            volume, amount, change, change_pct, timestamp``。
            若获取失败则返回空字典 ``{}``。
        """
        code = self._normalize_etf_code(code)
        cache_key = f"etf:realtime:{code}"

        cached = self._cache_get(cache_key)
        if cached:
            try:
                return json.loads(cached)
            except json.JSONDecodeError:
                pass

        if self.data_source == "akshare":
            data = self._realtime_via_akshare(code)
            # 主接口失败时，尝试备用接口（个股实时）
            if not data and _HAS_AKSHARE:
                data = self._realtime_via_akshare_fallback(code)
        else:
            data = self._realtime_via_tushare(code)

        if data:
            self._cache_set(cache_key, json.dumps(data, ensure_ascii=False), self.realtime_ttl)
            # 同步写本地缓存（供历史兜底时也能取到最新价）
            self._save_realtime_local(code, data)
            return data

        # 所有实时接口失败 -> 尝试从本地历史 CSV 取最近一条作为近似
        fallback = self._realtime_from_local(code)
        return fallback

    def _realtime_via_akshare_fallback(self, code: str) -> Dict[str, Any]:
        """实时行情备用接口：stock_bid_ask_em 或 stock_zh_a_spot_em"""
        try:
            # 用个股实时接口近似（ETF 与股票接口通用）
            df = self._retry_network(lambda: ak.stock_zh_a_spot_em(), max_attempts=2, base_delay=1.5)
            if df is None or df.empty:
                return {}
            # 统一代码列
            code_col = "代码" if "代码" in df.columns else df.columns[1]
            df[code_col] = df[code_col].astype(str)
            row = df[df[code_col] == code]
            if row.empty:
                return {}
            r = row.iloc[0]
            price = float(r.get("最新价", 0) or 0)
            pre_close = float(r.get("昨收", 0) or 0)
            change = price - pre_close if pre_close else 0.0
            change_pct = (change / pre_close * 100) if pre_close else 0.0
            return {
                "code": code,
                "name": str(r.get("名称", "")),
                "price": price,
                "open": float(r.get("今开", 0) or 0),
                "high": float(r.get("最高", 0) or 0),
                "low": float(r.get("最低", 0) or 0),
                "pre_close": pre_close,
                "volume": float(r.get("成交量", 0) or 0),
                "amount": float(r.get("成交额", 0) or 0),
                "change": round(change, 4),
                "change_pct": round(change_pct, 4),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:
            logger.debug(f"实时备用接口失败: {e}")
            return {}

    def _save_realtime_local(self, code: str, data: Dict[str, Any]) -> None:
        """将实时行情快照写入本地 JSON（断网时兜底）"""
        try:
            path = os.path.join(self._local_cache_dir, f"{code}_realtime.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except OSError as e:
            logger.warning(f"实时行情本地缓存写入失败: {code}: {e}")

    def _realtime_from_local(self, code: str) -> Dict[str, Any]:
        """从本地 JSON 加载实时行情快照（所有实时接口失败时兜底）"""
        try:
            path = os.path.join(self._local_cache_dir, f"{code}_realtime.json")
            if not os.path.exists(path):
                # 回退到历史 CSV 的最后一条
                hist_path = os.path.join(self._local_cache_dir, f"{code}_daily.csv")
                if os.path.exists(hist_path):
                    df = pd.read_csv(hist_path, encoding="utf-8-sig")
                    if not df.empty and "close" in df.columns:
                        last = df.iloc[-1]
                        close = float(last["close"])
                        pre_close = float(last.get("close", close))
                        return {
                            "code": code, "name": "",
                            "price": close, "pre_close": pre_close,
                            "change": 0.0, "change_pct": 0.0,
                            "timestamp": str(last.get("date", "")) + " (缓存)",
                        }
                return {}
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["timestamp"] = data.get("timestamp", "") + " (缓存)"
                return data
        except Exception as e:
            logger.debug(f"本地实时缓存加载失败: {e}")
            return {}

    # ---------- Akshare 实现 ----------
    def _realtime_via_akshare(self, code: str) -> Dict[str, Any]:
        """通过 Akshare（东财接口）获取 ETF 实时行情"""
        try:
            df = self._retry_network(lambda: ak.fund_etf_spot_em())
            if df is None or df.empty:
                return {}
            df["代码"] = df["代码"].astype(str)
            row = df[df["代码"] == code]
            if row.empty:
                logger.warning(f"Akshare 未匹配到 ETF 代码: {code}")
                return {}
            r = row.iloc[0]

            price = float(r.get("最新价", 0) or 0)
            pre_close = float(r.get("昨收", 0) or 0)
            change = price - pre_close if pre_close else 0.0
            change_pct = (change / pre_close * 100) if pre_close else 0.0

            return {
                "code": code,
                "name": str(r.get("名称", "")),
                "price": price,
                "open": float(r.get("今开", 0) or 0),
                "high": float(r.get("最高", 0) or 0),
                "low": float(r.get("最低", 0) or 0),
                "pre_close": pre_close,
                "volume": float(r.get("成交量", 0) or 0),
                "amount": float(r.get("成交额", 0) or 0),
                "change": round(change, 4),
                "change_pct": round(change_pct, 4),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:
            logger.error(f"Akshare 获取实时行情失败 code={code}: {e}")
            return {}

    # ---------- Tushare 实现 ----------
    def _realtime_via_tushare(self, code: str) -> Dict[str, Any]:
        """通过 Tushare 获取 ETF 实时行情

        优先使用 ``ts.realtime_quote``（免费实时接口），失败时回退到
        ``fund_daily`` 取最近一个交易日的日线作为近似。
        """
        # 实时接口
        try:
            ts_code = self._to_tushare_code(code)
            df = ts.realtime_quote(ts_code=ts_code, src="dc")
            if df is not None and not df.empty:
                r = df.iloc[0]
                price = float(r.get("price", 0) or 0)
                pre_close = float(r.get("pre_close", 0) or 0)
                change = price - pre_close if pre_close else 0.0
                change_pct = (change / pre_close * 100) if pre_close else 0.0
                return {
                    "code": code,
                    "name": str(r.get("name", "")),
                    "price": price,
                    "open": float(r.get("open", 0) or 0),
                    "high": float(r.get("high", 0) or 0),
                    "low": float(r.get("low", 0) or 0),
                    "pre_close": pre_close,
                    "volume": float(r.get("vol", 0) or 0),
                    "amount": float(r.get("amount", 0) or 0),
                    "change": round(change, 4),
                    "change_pct": round(change_pct, 4),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
        except Exception as e:
            logger.warning(f"Tushare 实时接口失败，回退到日线: {e}")

        # 回退：取最近交易日日线
        try:
            ts_code = self._to_tushare_code(code)
            df = self._ts_pro.fund_daily(ts_code=ts_code, limit=1)
            if df is None or df.empty:
                return {}
            r = df.iloc[0]
            close = float(r.get("close", 0) or 0)
            pre_close = float(r.get("pre_close", 0) or 0)
            change = close - pre_close if pre_close else 0.0
            change_pct = (change / pre_close * 100) if pre_close else 0.0
            trade_date = str(r.get("trade_date", ""))
            ts_str = f"{trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:8]} 15:00:00" if len(trade_date) == 8 else ""
            return {
                "code": code,
                "name": "",
                "price": close,
                "open": float(r.get("open", 0) or 0),
                "high": float(r.get("high", 0) or 0),
                "low": float(r.get("low", 0) or 0),
                "pre_close": pre_close,
                "volume": float(r.get("vol", 0) or 0),
                "amount": float(r.get("amount", 0) or 0),
                "change": round(change, 4),
                "change_pct": round(change_pct, 4),
                "timestamp": ts_str,
            }
        except Exception as e:
            logger.error(f"Tushare 日线回退失败 code={code}: {e}")
            return {}

    # =====================================================================
    # 公开接口：历史 K 线 + 技术指标
    # =====================================================================
    def get_history_data(self,
                        code: str,
                        start_date: str,
                        end_date: Optional[str] = None,
                        adjust: str = "qfq") -> pd.DataFrame:
        """获取历史日 K 线并计算基础技术指标

        Parameters
        ----------
        code : str
            ETF 代码。
        start_date : str
            起始日期 ``YYYY-MM-DD``。
        end_date : str, optional
            结束日期，默认为今天。
        adjust : str, default "qfq"
            复权方式：``qfq`` 前复权 / ``hfq`` 后复权 / ``""`` 不复权。

        Returns
        -------
        pandas.DataFrame
            列：``date, open, high, low, close, volume, amount, ma5, ma20, rsi``。
            按日期升序排列，失败时返回空 DataFrame。
        """
        code = self._normalize_etf_code(code)
        end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        cache_key = f"etf:history:{code}:{start_date}:{end_date}:{adjust}"
        # 全量缓存 key：不含日期区间，同一 code 复用，减少碎片化
        full_key = f"etf:history:full:{code}:{adjust}"
        local_cache_path = os.path.join(self._local_cache_dir, f"{code}_daily.csv")

        # 1. Redis 缓存命中（先区间 key，再全量 key 裁剪）
        for k in (cache_key, full_key):
            cached = self._cache_get(k)
            if cached:
                try:
                    df = pd.read_json(io.StringIO(cached), orient="records")
                    if not df.empty:
                        df["date"] = pd.to_datetime(df["date"])
                        logger.debug(f"历史数据命中 Redis 缓存: {code} ({k})")
                        return self._slice_by_range(df, start_date, end_date)
                except Exception as e:
                    logger.warning(f"历史数据缓存反序列化失败: {e}")

        # 2. 拉取原始数据（主数据源）
        if self.data_source == "akshare":
            # 主接口：新浪 fund_etf_hist_sina（稳定，东财 fund_etf_hist_em 常被限流）
            df = self._history_via_akshare(code, start_date, end_date, adjust)
            # 主接口失败时，尝试备用接口（东财 + 腾讯）
            if (df is None or df.empty) and _HAS_AKSHARE:
                logger.info(f"新浪主接口为空，尝试备用接口: {code}")
                df = self._history_via_akshare_fallback(code, start_date, end_date, adjust)
        else:
            df = self._history_via_tushare(code, start_date, end_date, adjust)

        # 3. 主数据源成功 -> 计算指标、写缓存、写本地 CSV 兜底
        if df is not None and not df.empty:
            df = self._calc_indicators(df)
            # 写 Redis 缓存（区间 key + 全量 key，减少碎片化）
            try:
                self._cache_set(cache_key, df.to_json(orient="records", date_format="iso"),
                                self.history_ttl)
                self._cache_set(full_key, df.to_json(orient="records", date_format="iso"),
                                self.history_ttl)
            except Exception as e:
                logger.warning(f"历史数据缓存写入失败: {e}")
            # 写本地 CSV（数据源失败时下次可直接用）
            try:
                df.to_csv(local_cache_path, index=False, encoding="utf-8-sig")
                logger.debug(f"历史数据已写入本地缓存: {local_cache_path}")
            except Exception as e:
                logger.warning(f"本地 CSV 缓存写入失败: {e}")
            return df

        # 4. 主数据源失败 -> 尝试加载本地 CSV 兜底
        logger.warning(f"主数据源为空，尝试本地 CSV 兜底: {code}")
        df = self._load_local_cache(local_cache_path, start_date, end_date)
        if df is not None and not df.empty:
            logger.info(f"已加载本地缓存数据: {code}（{len(df)} 条，最后更新 {df['date'].max().date()}）")
            return df

        # 5. 本地也无缓存 -> 返回空（调用方会回退合成数据）
        logger.error(f"所有数据源均失败且无本地缓存: {code}")
        return pd.DataFrame()

    # ---------- Akshare 历史实现 ----------
    def _history_via_akshare(self, code: str, start_date: str,
                             end_date: str, adjust: str) -> pd.DataFrame:
        """主接口：新浪 fund_etf_hist_sina

        新浪接口稳定且不限流，返回全历史数据（不接 start/end 参数，需本地过滤）。
        列名已是英文：date/open/high/low/close/volume/amount/postVol/postAmt。
        ETF 一般不需要复权（无分红送股），adjust 参数在此忽略。

        之前用东财 fund_etf_hist_em 作主接口，但其频繁被东财服务器限流
        （RemoteDisconnected: Remote end closed connection），已降为备选。
        """
        try:
            # 新浪接口需要带前缀的代码：sh510300 / sz159915
            sina_symbol = ("sh" if code.startswith(("5", "6", "9")) else "sz") + code
            df = self._retry_network(lambda: ak.fund_etf_hist_sina(symbol=sina_symbol))
            if df is None or df.empty:
                return pd.DataFrame()
            # 统一列名（新浪已返回英文列名，但兼容中文情况）
            df = df.rename(columns={
                "日期": "date", "date": "date",
                "开盘": "open", "open": "open",
                "最高": "high", "high": "high",
                "最低": "low", "low": "low",
                "收盘": "close", "close": "close",
                "成交量": "volume", "volume": "volume",
                "成交额": "amount", "amount": "amount",
            })
            if "date" not in df.columns:
                logger.warning(f"新浪接口未返回 date 列: {list(df.columns)}")
                return pd.DataFrame()
            df["date"] = pd.to_datetime(df["date"])
            # 过滤日期范围（新浪返回全历史，需本地裁剪）
            df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
            if df.empty:
                logger.warning(f"新浪接口数据在 {start_date}~{end_date} 范围内为空: {code}")
                return pd.DataFrame()
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            keep = [c for c in ["date", "open", "high", "low", "close", "volume", "amount"] if c in df.columns]
            return df[keep].sort_values("date").reset_index(drop=True)
        except Exception as e:
            logger.error(f"新浪接口获取历史数据失败 code={code}: {e}")
            return pd.DataFrame()

    # ---------- Tushare 历史实现 ----------
    def _history_via_tushare(self, code: str, start_date: str,
                             end_date: str, adjust: str) -> pd.DataFrame:
        try:
            ts_code = self._to_tushare_code(code)
            df = self._ts_pro.fund_daily(
                ts_code=ts_code,
                start_date=start_date.replace("-", ""),
                end_date=end_date.replace("-", ""),
            )
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns={"trade_date": "date", "vol": "volume"})
            df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
            keep = ["date", "open", "high", "low", "close", "volume", "amount"]
            df = df[[c for c in keep if c in df.columns]]
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df.sort_values("date").reset_index(drop=True)
        except Exception as e:
            logger.error(f"Tushare 获取历史数据失败 code={code}: {e}")
            return pd.DataFrame()

    # ---------- Akshare 备用历史接口（主接口限流时使用） ----------
    def _history_via_akshare_fallback(self, code: str, start_date: str,
                                      end_date: str, adjust: str) -> pd.DataFrame:
        """Akshare 主接口（新浪）失败时的备用方案：依次尝试东财、腾讯接口"""
        # 备选 1：东财 fund_etf_hist_em（限流频发，但偶尔可用）
        # 备选 2：腾讯 stock_zh_a_daily
        for fetcher_name, fetcher in [
            ("em", lambda: ak.fund_etf_hist_em(
                symbol=code, period="daily",
                start_date=start_date.replace("-", ""),
                end_date=end_date.replace("-", ""),
                adjust=adjust if adjust else "",
            )),
            ("tencent", lambda: ak.stock_zh_a_daily(
                symbol=("sh" if code.startswith(("5", "6", "9")) else "sz") + code,
                start_date=start_date.replace("-", ""),
                end_date=end_date.replace("-", ""),
                adjust=adjust if adjust else "",
            )),
        ]:
            try:
                df = self._retry_network(fetcher, max_attempts=2, base_delay=1.5)
                if df is None or df.empty:
                    continue
                # 统一列名（不同接口返回中文/英文列名）
                rename_map = {
                    "日期": "date", "date": "date",
                    "开盘": "open", "open": "open",
                    "最高": "high", "high": "high",
                    "最低": "low", "low": "low",
                    "收盘": "close", "close": "close",
                    "成交量": "volume", "volume": "volume",
                    "成交额": "amount", "amount": "amount",
                }
                df = df.rename(columns=rename_map)
                if "date" not in df.columns:
                    continue
                df["date"] = pd.to_datetime(df["date"])
                for col in ["open", "high", "low", "close", "volume", "amount"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                keep = [c for c in ["date", "open", "high", "low", "close", "volume", "amount"] if c in df.columns]
                df = df[keep].sort_values("date").reset_index(drop=True)
                # 过滤日期范围
                df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
                if not df.empty:
                    logger.info(f"备用接口 {fetcher_name} 成功获取: {code}（{len(df)} 条）")
                    return df
            except Exception as e:
                logger.debug(f"备用接口 {fetcher_name} 失败: {e}")
                continue
        return pd.DataFrame()

    # ---------- 本地 CSV 缓存加载 ----------
    @staticmethod
    def _load_local_cache(path: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """从本地 CSV 加载历史数据兜底（数据源完全失败时使用）"""
        if not os.path.exists(path):
            return None
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
            if df.empty or "date" not in df.columns:
                return None
            df["date"] = pd.to_datetime(df["date"])
            # 过滤日期范围
            df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
            if df.empty:
                return None
            # 确保数值列
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df.sort_values("date").reset_index(drop=True)
        except Exception as e:
            logger.warning(f"本地缓存加载失败: {e}")
            return None

    # =====================================================================
    # 分钟级数据（Intraday Data）
    # =====================================================================
    def get_intraday_data(
        self,
        code: str,
        period: str = "5",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取 ETF 分钟级 K 线数据

        Parameters
        ----------
        code : str
            ETF 代码，如 ``510300``。
        period : str, default "5"
            K 线周期，可选 ``"1"`` / ``"5"`` / ``"15"`` / ``"30"`` / ``"60"``（分钟）。
        start_date : str, optional
            起始日期 ``YYYY-MM-DD``。None 时默认近 5 个交易日。
        end_date : str, optional
            结束日期。None 时默认今天。

        Returns
        -------
        DataFrame
            列：datetime / open / high / low / close / volume / amount。
        """
        if not _HAS_AKSHARE:
            raise ImportError("未安装 akshare，请执行: pip install akshare")

        today = datetime.now().strftime("%Y-%m-%d")
        end_date = end_date or today
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")

        cache_key = f"{code}_min{period}_{start_date}_{end_date}"
        cache_ttl = 30  # 分钟线缓存 30 秒

        # Redis 缓存
        if self.use_cache and self._redis_client:
            cached = self._cache_get(cache_key)
            if cached:
                try:
                    df = pd.read_json(io.StringIO(cached), orient="records")
                    if not df.empty:
                        logger.debug(f"分钟线缓存命中: {cache_key}")
                        return df
                except Exception as e:
                    logger.warning(f"分钟线缓存反序列化失败: {e}")

        df = self._retry_network(
            lambda: self._intraday_via_akshare(code, period, start_date, end_date),
            max_attempts=3,
        )

        if df is not None and not df.empty and self.use_cache and self._redis_client:
            self._cache_set(cache_key, df.to_json(orient="records", date_format="iso"), ttl=cache_ttl)

        return df if df is not None else pd.DataFrame()

    def _intraday_via_akshare(
        self, code: str, period: str, start_date: str, end_date: str,
    ) -> pd.DataFrame:
        """通过 akshare 获取分钟级 K 线

        优先使用东财 fund_etf_hist_min_em，失败时回退到 stock_zh_a_hist_min_em。
        """
        try:
            # 东财 ETF 分钟线
            df = ak.fund_etf_hist_min_em(
                symbol=code, period=period,
                start_date=f"{start_date} 09:30:00",
                end_date=f"{end_date} 15:00:00",
                adjust="",
            )
            if df is not None and not df.empty:
                return self._normalize_intraday(df)
        except Exception as e:
            logger.debug(f"fund_etf_hist_min_em 失败: {e}")

        try:
            # 备选：stock_zh_a_hist_min_em
            symbol = ("sh" if code.startswith(("5", "6", "9")) else "sz") + code
            df = ak.stock_zh_a_hist_min_em(
                symbol=symbol, period=period,
                start_date=f"{start_date} 09:30:00",
                end_date=f"{end_date} 15:00:00",
                adjust="",
            )
            if df is not None and not df.empty:
                return self._normalize_intraday(df)
        except Exception as e:
            logger.debug(f"stock_zh_a_hist_min_em 失败: {e}")

        return pd.DataFrame()

    @staticmethod
    def _normalize_intraday(df: pd.DataFrame) -> pd.DataFrame:
        """统一分钟线列名"""
        rename_map = {
            "时间": "datetime", "datetime": "datetime",
            "日期时间": "datetime",
            "开盘": "open", "open": "open",
            "最高": "high", "high": "high",
            "最低": "low", "low": "low",
            "收盘": "close", "close": "close",
            "成交量": "volume", "volume": "volume",
            "成交额": "amount", "amount": "amount",
        }
        df = df.rename(columns=rename_map)
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        keep = [c for c in ["datetime", "open", "high", "low", "close", "volume", "amount"]
                if c in df.columns]
        return df[keep].reset_index(drop=True)

    def get_realtime_quotes(self, codes: List[str]) -> pd.DataFrame:
        """批量获取多只 ETF 实时行情

        利用 ``fund_etf_spot_em`` 全表缓存一次抓取，避免逐只查询。

        Parameters
        ----------
        codes : list[str]
            ETF 代码列表。

        Returns
        -------
        DataFrame
            列：code / name / price / change / change_pct / volume / amount。
        """
        if not _HAS_AKSHARE:
            raise ImportError("未安装 akshare，请执行: pip install akshare")

        try:
            df = self._retry_network(lambda: ak.fund_etf_spot_em())
            if df is None or df.empty:
                return pd.DataFrame()

            df["代码"] = df["代码"].astype(str)
            mask = df["代码"].isin([str(c) for c in codes])
            filtered = df[mask]

            if filtered.empty:
                return pd.DataFrame()

            rows = []
            for _, r in filtered.iterrows():
                rows.append({
                    "code": str(r.get("代码", "")),
                    "name": str(r.get("名称", "")),
                    "price": float(r.get("最新价", 0) or 0),
                    "change": float(r.get("涨跌额", 0) or 0),
                    "change_pct": float(r.get("涨跌幅", 0) or 0),
                    "volume": float(r.get("成交量", 0) or 0),
                    "amount": float(r.get("成交额", 0) or 0),
                })
            return pd.DataFrame(rows)
        except Exception as e:
            logger.error(f"批量实时行情获取失败: {e}")
            return pd.DataFrame()

    # =====================================================================
    # 技术指标计算
    # =====================================================================
    @staticmethod
    def _calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """计算技术指标：MA5、MA20、RSI(14)

        - MA5 / MA20：简单移动平均
        - RSI(14)：相对强弱指数，采用 Wilder 平滑法
        - 优先使用 TA-Lib；未安装时回退到 pandas/numpy 实现
        """
        from analysis.factors.indicators import add_indicators

        df = df.copy()
        # 防御性处理
        if "close" not in df.columns or df["close"].isna().all():
            df["ma5"] = np.nan
            df["ma20"] = np.nan
            df["rsi"] = np.nan
            return df

        # ---- 移动平均 ----
        df["ma5"] = df["close"].rolling(window=5, min_periods=1).mean()
        df["ma20"] = df["close"].rolling(window=20, min_periods=1).mean()

        # ---- RSI ----
        if _HAS_TALIB:
            try:
                df["rsi"] = talib.RSI(df["close"].to_numpy(dtype=float), timeperiod=14)
                return df
            except Exception as e:
                logger.warning(f"TA-Lib 计算 RSI 失败，回退到 pandas: {e}")

        # pandas 回退实现（Wilder 平滑），复用统一指标库保持一致
        df = add_indicators(df, ma_windows=None, rsi_period=14)
        return df
