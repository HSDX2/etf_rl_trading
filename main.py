"""ETF 强化学习交易系统 - 主入口

第一步：环境搭建与数据管道验证。
运行后会输出默认 ETF 的实时行情与历史 K 线摘要，用于确认数据管道可用。
"""
import logging
import sys
from datetime import datetime, timedelta

from config.settings import get_settings
from data.data_loader import ETFDataProvider


def setup_logging(level: str = "INFO") -> None:
    """配置日志格式（复用统一日志配置模块）"""
    from config.logging_setup import setup_logging as _setup
    _setup(level=level)


def run_data_pipeline_demo(provider: ETFDataProvider, etf_code: str) -> int:
    """数据管道冒烟测试：实时行情 + 历史 K 线 + 技术指标

    Returns
    -------
    int
        0 表示成功，非 0 表示失败，便于脚本化判断。
    """
    log = logging.getLogger("main")
    log.info("=" * 60)
    log.info(f"数据管道冒烟测试 | ETF={etf_code}")
    log.info("=" * 60)

    # ---------- 1. 实时行情 ----------
    log.info("[1/2] 获取实时行情 ...")
    rt = provider.get_realtime_data(etf_code)
    if not rt:
        log.error(f"实时行情获取失败：{etf_code}")
    else:
        log.info(
            f"  名称: {rt.get('name')}  最新价: {rt.get('price')}  "
            f"涨跌幅: {rt.get('change_pct')}%  时间: {rt.get('timestamp')}"
        )

    # ---------- 2. 历史 K 线 ----------
    start = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
    log.info(f"[2/2] 获取历史 K 线（自 {start}） ...")
    hist = provider.get_history_data(etf_code, start_date=start)
    if hist.empty:
        log.error(f"历史数据获取失败：{etf_code}")
        return 1

    log.info(f"  共 {len(hist)} 条记录")
    log.info(f"  列: {list(hist.columns)}")
    log.info("  最近 5 个交易日:")
    # 只展示关键字段便于查看
    show_cols = [c for c in ["date", "close", "ma5", "ma20", "rsi"] if c in hist.columns]
    display = hist[show_cols].tail(5).copy()
    display["date"] = display["date"].dt.strftime("%Y-%m-%d")
    for _, row in display.iterrows():
        log.info(f"    {row.to_dict()}")

    # ---------- 简单完整性校验 ----------
    na_count = hist[["ma5", "ma20", "rsi"]].isna().sum().to_dict()
    log.info(f"  指标缺失值统计: {na_count}")
    return 0


def main() -> int:
    settings = get_settings()
    setup_logging(settings.LOG_LEVEL)
    log = logging.getLogger("main")

    try:
        provider = ETFDataProvider(
            data_source=settings.DATA_SOURCE,
            tushare_token=settings.TUSHARE_TOKEN,
            redis_url=settings.REDIS_URL,
            use_cache=settings.USE_CACHE,
            realtime_ttl=settings.REALTIME_CACHE_TTL,
            history_ttl=settings.HISTORY_CACHE_TTL,
        )
    except Exception as e:
        log.error(f"数据提供者初始化失败: {e}")
        log.error("提示：若使用 akshare，请执行 pip install akshare；"
                  "若使用 tushare，请在 .env 中配置 TUSHARE_TOKEN")
        return 2

    code = settings.DEFAULT_ETF_CODE
    return run_data_pipeline_demo(provider, code)


if __name__ == "__main__":
    sys.exit(main())
