# 配置项说明

全部配置由 `config/settings.py` 的 `Settings` 统一读取：**优先环境变量，其次 `.env` 文件，最后默认值**。通过 `get_settings()` 获取单例。

```bash
cp .env.example .env      # macOS / Linux
copy .env.example .env    # Windows
```

> `.env` 已被 `.gitignore` 排除，不会进入版本库。请勿把真实 Token 提交到仓库。

## 1. 数据源

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DATA_SOURCE` | `akshare` | 数据源：`akshare`（免 Token）/ `tushare`（需 Token） |
| `TUSHARE_TOKEN` | *(空)* | Tushare Pro Token，仅当 `DATA_SOURCE=tushare` 时必填 |
| `DEFAULT_ETF_CODE` | `510300` | 默认标的：510300 沪深300ETF / 159915 创业板ETF / 512880 证券ETF |

## 2. Redis 缓存

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis 连接串；不可用时自动降级直连 |
| `USE_CACHE` | `true` | 是否启用缓存 |
| `REALTIME_CACHE_TTL` | `10` | 实时行情缓存秒数 |
| `HISTORY_CACHE_TTL` | `43200` | 历史 K 线缓存秒数（12 小时） |

## 3. 日志

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR`，由 `config/logging_setup.py` 统一应用并轮转 |

## 4. 强化学习

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RL_ALGO` | `PPO` | 训练算法：`PPO` / `A2C` |
| `RL_WINDOW` | `20` | 观测窗口长度（9 维特征 × window） |
| `RL_INITIAL_BALANCE` | `100000` | 初始资金 |

## 5. 交易与模拟盘

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PAPER_TRADING_DIR` | 项目 `data/` | 模拟盘组合与成交记录落盘目录 |
| `PAPER_INITIAL_CAPITAL` | `100000` | 模拟盘初始资金 |
| `BROKER_TYPE` | `sim` | 券商类型：`sim` / `qmt` / `ptrade` |
| `BROKER_ACCOUNT_ID` | *(空)* | 资金账号 |
| `BROKER_ALLOW_LIVE` | `false` | 实盘总开关，**默认关闭**，需显式开启 |
| `BROKER_QMT_PATH` | *(空)* | QMT 终端安装路径 |

## 6. 消息推送

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `NOTIFY_ENABLED` | `false` | 是否启用通知 |
| `NOTIFY_WEBHOOK_URL` | *(空)* | 企业微信机器人 Webhook |
| `NOTIFY_SERVERCHAN_KEY` | *(空)* | Server 酱 SendKey |
| `NOTIFY_BARK_URL` | *(空)* | Bark 推送地址（iOS） |

## 7. 策略寻优（Optuna）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OPTUNA_N_TRIALS` | `50` | 默认试验次数 |
| `OPTUNA_OBJECTIVE` | `sharpe` | 优化目标（`sharpe` / `total_return` / `max_drawdown` 等） |

## 8. 因子库 / 多因子选股

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `FACTOR_DEFAULT_POOL` | `ret_20,ma_deviation,vol_20,atr_percent,volume_ratio,obv_trend,rsi,macd` | 默认因子池（逗号分隔） |
| `FACTOR_FORWARD_DAYS` | `5` | IC 分析前视期（持有天数） |
| `FACTOR_TOP_N` | `3` | 多因子选股默认持仓数 |
| `FACTOR_REBALANCE_DAYS` | `5` | 默认调仓间隔（交易日） |
| `FACTOR_CACHE_TTL` | `86400` | 因子数据缓存秒数（24 小时） |

## 9. LLM（AI 策略生成器 / AI 报告）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | *(空)* | 优先读取；未设置时回退到环境变量 `ARK_API_KEY` |
| `LLM_BASE_URL` | `https://api.deepseek.com/v1` | OpenAI 兼容端点，可换 Qwen / 智谱 / 通义等 |
| `LLM_MODEL` | `deepseek-chat` | 模型名 |
| `LLM_TEMPERATURE` | `0.2` | 采样温度 |
| `LLM_MAX_TOKENS` | `2048` | 单次最大生成 token |
| `LLM_MIN_INTERVAL` | `1.2` | 两次请求最小间隔（秒），防限流 |
| `LLM_REQUEST_JITTER` | `0.3` | 请求随机抖动（秒） |
| `LLM_MAX_RETRIES` | `4` | 限流/抖动最大重试次数 |
| `LLM_RETRY_BASE_DELAY` | `1.5` | 退避基础延迟（秒），按 2^n 增长 |
| `LLM_REQUEST_TIMEOUT` | `60` | 单次请求超时（秒） |
| `LLM_CACHE_ENABLED` | `true` | 相同请求结果缓存 |
| `LLM_CACHE_TTL` | `120` | 缓存有效期（秒） |

## 10. API / CORS

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CORS_ALLOW_ORIGINS` | `http://localhost:3000,http://localhost:8080,http://127.0.0.1:3000,http://127.0.0.1:8080` | 跨域白名单，逗号分隔；为空时回退为 `*`。生产环境务必收紧 |

## 11. 配置读取规则

```
环境变量  >  .env 文件  >  Settings 默认值
```

- `.env` 从**项目根目录**加载（`config/settings.py` 中按 `__file__` 定位）。
- 布尔值：`1/true/yes/y` 视为真，其余为假。
- 修改 `.env` 后需重启进程（`Settings` 为进程内单例）。
