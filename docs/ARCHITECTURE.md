# 架构设计

本文说明 `etf_rl_trading` 的分层结构、关键数据流、核心抽象与扩展点。

## 1. 设计目标

| 目标 | 落地方式 |
| --- | --- |
| 研究与交易同源 | 回测与实盘共用同一套 `PolicyFn` 与风控闸门，避免「回测一套、实盘一套」 |
| 策略可插拔 | 所有策略收敛为 `Callable[[np.ndarray], int]` 或模板配置字典 |
| 外部依赖可选 | Redis 缺失自动降级直连；RL 依赖单独安装；券商接口按需启用 |
| 前端不阻塞核心 | Streamlit / FastAPI 只调用业务层，不内嵌业务逻辑 |
| 数据可缓存 | 实时 / 历史 / 因子三类缓存各自独立 TTL |

## 2. 分层与依赖方向

```
展示层  app/ (Streamlit)      api/ (FastAPI)
              │                    │
              └──────────┬─────────┘
                         ▼
业务层  strategies/  agents/  analysis/  trading/
                             │
                             ▼
数据层  data/data_loader.py  →  akshare / tushare  →  Redis
```

依赖只能自上而下：`analysis` 不反向依赖 `app`，`data` 不依赖任何业务模块。

| 层 | 目录 | 职责 |
| --- | --- | --- |
| 配置 | `config/` | `Settings` 单例（环境变量）、统一日志 |
| 数据 | `data/` | 双数据源适配、缓存、字段标准化 |
| 分析 | `analysis/` | 指标、形态、因子、组合、风险、报告 |
| 策略 | `strategies/` | 回测器、网格、轮动、模板 |
| 智能体 | `agents/` | Gym 环境、RL 训练与策略适配 |
| 交易 | `trading/` | 模拟盘、券商适配、风控闸门、通知 |
| 接口 | `api/` | REST 封装 |
| 展示 | `app/` | Streamlit 量化驾驶舱 |

## 3. 数据层

`data.ETFDataProvider` 是唯一数据入口：

```python
provider = ETFDataProvider(
    data_source="akshare",          # 或 "tushare"
    tushare_token=None,
    redis_url="redis://localhost:6379/0",
    use_cache=True,
    realtime_ttl=10,
    history_ttl=43200,
)
```

- **字段标准化**：统一输出 `date, open, high, low, close, volume, amount, ma5, ma20, rsi`，供 `ETFTradingEnv` 与各分析模块直接消费。
- **缓存分级**：
  | 数据 | TTL 配置 | 默认值 |
  | --- | --- | --- |
  | 实时行情 | `REALTIME_CACHE_TTL` | 10 秒 |
  | 历史 K 线 | `HISTORY_CACHE_TTL` | 12 小时 |
  | 因子数据 | `FACTOR_CACHE_TTL` | 24 小时 |
- **降级策略**：Redis 不可用时按直连处理；主数据源失败时可回落备用源（由 `DATA_SOURCE` 决定主源）。

## 4. 分析与因子层

- **技术分析**：形态识别、多周期共振、资金流评分、支撑阻力、绩效、归因、相对强度、板块热力图、折溢价套利。
- **因子体系**：
  - `analysis/factors/factor_base.py`：`FactorBase` 抽象基类 + 注册表 + 注册装饰器；
  - `analysis/factors/engine.py`：批量计算入口（单因子 / 多因子 / 截面 / 面板）；
  - 因子类别：`momentum`、`trend`、`volatility`、`volume_flow`、`fundamental`；
  - `preprocessing.py`：标准化、去极值、缺失填充、中性化；
  - `analysis/factor_analysis.py`：IC / IR 有效性评估；
  - `analysis/multi_factor_selection.py`：打分（等权 / 自定义 / 风险平价 / Optuna 优化）→ Top N → 定期调仓回测 → walk-forward。
- **指标收敛**：`analysis/factors/indicators.py` 统一实现 MA、RSI（Wilder 平滑）等，避免各模块重复造轮子。

## 5. 策略抽象与回测

统一接口：

```python
PolicyFn = Callable[[np.ndarray], int]   # 0=持有 1=买入 2=卖出
```

`strategies.backtest.run_backtest(df, policy_fn, ...)` 把策略放进 `ETFTradingEnv` 跑一个完整 episode，输出净值曲线、夏普、最大回撤、胜率等；`compare_strategies` 对多策略横向对比，内置买入持有 / MA 金叉 / RSI 作为基准。

三类策略：

| 类型 | 实现 | 说明 |
| --- | --- | --- |
| 网格 | `strategies/grid.py` | 按支撑阻力或价格区间布网，逐格成交，支持手续费与资金约束 |
| 轮动 | `strategies/rotation.py` | 因子打分选 Top N、调仓频率、权重优化、walk-forward、相关性过滤、Markowitz、衰减分析 |
| 模板 | `strategies/templates/` | 7 个规则模板 + 网格/轮动配置模板，供 AI 生成器填充 |

## 6. 强化学习环境

`agents.env.ETFTradingEnv` 遵循 Gymnasium 接口：

- **状态**：9 维特征 × `window` 堆叠 —— 日收益、对数收益、MA5 偏离、MA20 偏离、RSI 归一化、20 日成交量 z-score、当日振幅、仓位占比、现金占比。
- **动作**：离散 3 动作（持有 / 买入 / 卖出），每次动用账户价值的 `trade_unit_pct`。
- **奖励**：`differential_sharpe`（默认，Moody & Saffell 2001）/ `log_return` / `return`。
- **成本**：单边 `transaction_cost`（默认 `3e-4`）。
- **终止**：数据耗尽，或净值跌破 `min_balance_ratio`（默认 0.5）。

训练侧 `agents.model`：

```python
model = train_agent(df, algo="PPO", total_timesteps=100_000, save_path="models/ppo.zip")
policy = rl_policy(model, deterministic=True)   # 直接喂给 run_backtest
```

## 7. 风控与交易

- **风险计划**：`analysis.risk_manager.risk_plan` 输入入场价、ATR、账户规模，输出止损 / 止盈 / 仓位；配套 `kelly_position`、`scaling_plan`、`trailing_stop`、`risk_alert`、`portfolio_var`、`stress_test`、`monte_carlo_simulation`、`atr_position_sizing`。
- **模拟盘**：`trading.paper.PaperTrader` 以 JSON 持久化组合，支持下单、持仓、历史、绩效。
- **券商层**：`BrokerBase` 抽象 → `SimBroker` / `QMTBroker` / `PtradeBroker`；`RiskGate` 在订单落地前做仓位与敞口校验；`SignalExecutor` 负责信号 → 订单。
- **通知**：`NotificationManager` 支持企业微信 Webhook、Server 酱、Bark，用于止损止盈与预警推送。

## 8. 接口与展示

- **FastAPI**（`api/server.py`）：同步调用 `ETFDataProvider` 与业务函数，CORS 白名单由 `CORS_ALLOW_ORIGINS` 控制；默认监听 `0.0.0.0:8000`。
- **Streamlit**（`app/dashboard.py`）：直接 import 业务模块，多 Tab 组织；AI 策略与因子分析拆到 `tabs_ai_strategy.py` / `tabs_factor.py`。

## 9. 扩展点

| 需求 | 做法 |
| --- | --- |
| 新增因子 | 继承 `FactorBase`，用注册装饰器登记，即可被引擎 / IC 分析 / 选股复用 |
| 新增策略 | 实现 `policy_fn(obs) -> int`；或在 `templates/` 增加模板配置 |
| 新增数据源 | 在 `ETFDataProvider` 增加分支，保持输出字段不变 |
| 新增券商 | 继承 `BrokerBase` 实现下单 / 查询，注册到 `create_broker` |
| 新增通知渠道 | 在 `NotificationManager` 增加发送方法 |
| 新增前端 | 只依赖 `api/` 的 REST 契约即可 |

## 10. 已知限制

- 无关系型数据库，模拟盘与策略状态以 JSON / JSONL 落盘，适合单机单用户。
- 回测为单标的 episode 级；组合层面依赖轮动引擎与组合优化器，非逐笔撮合。
- 行情与交易日历依赖第三方接口，接口限流或字段变动会影响可用性。
- 实盘接口（QMT / Ptrade）需要本地终端与账户权限，默认关闭（`BROKER_ALLOW_LIVE=false`）。
