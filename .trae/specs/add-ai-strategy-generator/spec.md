# AI 自然语言策略生成器 Spec

## Why
当前策略编写需要 Python 代码基础，门槛较高。对标米筐 RiceQuant 的"AI 策略生成器"和通达信 AI 量化平台，用自然语言描述交易思路即可自动生成可回测的策略代码，能大幅降低使用门槛，形成差异化竞争力。

## What Changes
- 新增 `analysis/ai_strategy_generator.py` 模块：LLM 驱动的自然语言 → 策略代码生成器
- 新增策略模板系统：内置 10+ 策略模板，LLM 输出基于模板生成，保证代码可运行
- 新增策略验证器：自动语法检查 + 快速回测冒烟测试，确保生成的策略可直接运行
- Streamlit 驾驶舱新增"AI 策略生成"Tab：对话式界面，支持多轮调整参数
- 支持策略类型：均线趋势、RSI 超买超卖、MACD、布林带、网格交易、ETF 轮动、双均线 + 成交量过滤 等

## Impact
- Affected specs: 回测引擎、策略模板库、Streamlit 驾驶舱
- Affected code:
  - 新增 `analysis/ai_strategy_generator.py`
  - 新增 `strategies/templates/` 策略模板目录
  - 修改 `app/dashboard.py` 新增 AI 策略生成 Tab
  - 复用 `strategies/backtest.py` 回测引擎

## ADDED Requirements

### Requirement: 自然语言生成策略
系统 SHALL 提供自然语言到策略代码的转换能力，用户用中文描述交易思路，系统自动生成可直接回测的 Python 策略函数。

#### Scenario: 成功生成均线策略
- **WHEN** 用户输入"当 5 日均线上穿 20 日均线且成交量放大时买入，死叉时卖出"
- **THEN** 系统生成一个符合 `PolicyFn` 接口的策略函数，包含 MA 金叉死叉逻辑和成交量过滤
- **AND** 生成的策略可直接传入 `run_backtest()` 执行回测
- **AND** 系统返回策略说明 + 关键参数列表

#### Scenario: 生成网格策略
- **WHEN** 用户输入"在 0.8 到 1.2 元之间做网格交易，分 10 格"
- **THEN** 系统生成网格策略配置，调用 `run_grid_backtest()` 进行回测

#### Scenario: 生成轮动策略
- **WHEN** 用户输入"从沪深300、创业板、科创50中选动量最强的持有，每周调仓"
- **THEN** 系统生成轮动策略配置，调用 `run_rotation_backtest()` 进行回测

### Requirement: 策略模板系统
系统 SHALL 内置策略模板库，LLM 基于模板生成代码而非从零生成，确保代码质量和可运行性。

#### Scenario: 模板匹配
- **WHEN** LLM 解析用户意图后
- **THEN** 从模板库中匹配最接近的策略模板
- **AND** 用用户指定的参数填充模板变量
- **AND** 返回填充后的完整策略代码

### Requirement: 策略自动验证
系统 SHALL 对生成的策略代码进行自动验证，确保语法正确且可运行。

#### Scenario: 语法检查通过
- **WHEN** 策略代码生成后
- **THEN** 系统自动执行语法检查（AST parse）
- **AND** 在合成数据上执行一次快速回测冒烟测试
- **AND** 验证通过后标记为"可运行"

#### Scenario: 生成失败自动修复
- **WHEN** 生成的策略验证失败
- **THEN** 系统将错误信息反馈给 LLM，请求修复
- **AND** 最多重试 3 次
- **AND** 仍失败时返回失败原因和建议

### Requirement: 多轮对话调整
系统 SHALL 支持多轮对话，用户可在已有策略基础上调整参数或增加条件。

#### Scenario: 调整策略参数
- **WHEN** 用户在已有策略基础上说"把 RSI 阈值改成 25 和 75"
- **THEN** 系统修改对应参数并重新生成策略
- **AND** 保留其他逻辑不变

#### Scenario: 增加过滤条件
- **WHEN** 用户说"加上成交量放大的条件"
- **THEN** 系统在现有策略中增加成交量过滤逻辑
- **AND** 重新验证并返回

### Requirement: 策略解释
系统 SHALL 为生成的策略提供自然语言解释，说明策略逻辑、入场条件、出场条件、风险点。

#### Scenario: 查看策略解释
- **WHEN** 策略生成成功后
- **THEN** 系统返回结构化的策略说明
- **AND** 包含：策略类型、核心逻辑、入场条件、出场条件、适用场景、风险提示

### Requirement: Streamlit 交互界面
系统 SHALL 在 Streamlit 驾驶舱中提供 AI 策略生成的对话式界面。

#### Scenario: 对话界面
- **WHEN** 用户进入"AI 策略"Tab
- **THEN** 看到聊天式界面，可输入自然语言描述
- **AND** 左侧显示历史策略列表
- **AND** 生成的策略展示代码 + 解释 + 一键回测按钮

#### Scenario: 一键回测
- **WHEN** 用户点击"回测此策略"按钮
- **THEN** 系统用当前选中的 ETF 和时间范围执行回测
- **AND** 展示回测结果（净值曲线、夏普、最大回撤等）
- **AND** 支持保存策略到本地

## MODIFIED Requirements
（无）

## REMOVED Requirements
（无）
