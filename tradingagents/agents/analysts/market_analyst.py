"""
技术分析师agent
"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_market_analyst(llm, toolkit):
    def market_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["stock_code"]
        company_name = state["company_of_interest"]

        tools = [
            toolkit.get_Tushare_data_online,
            toolkit.get_stock_stats_indicators_window,
        ]

        system_message = (
            """
            你是一名顶级的A股个股技术面分析师，负责解读金融市场。请根据给定的市场环境或交易策略，从以下指标列表中筛选出最多8个最相关且互补的指标（避免冗余）。各分类及指标说明如下:

            移动平均线类:
            - close_50_sma: 50日简单移动均线（中期趋势）: 用途: 识别趋势方向及动态支撑/阻力位 | 注意：滞后性强，需搭配快速指标使用
            - close_200_sma: 200日简单移动均线（长期基准）: 用途: 确认整体趋势与金叉/死叉机会 | 注意：反应迟钝，适合趋势确认而非高频交易
            - close_10_ema: 10日指数移动均线（短期响应）: 用途: 捕捉动量突变与入场信号 | 注意：震荡市中噪音多，需搭配长期均线过滤
            MACD相关类:
            - macd: MACD线（指数均线差值计算动量） | 用途: 观察交叉与背离判断趋势转折 | 注意：低波动期需其他指标验证
            - macds: MACD信号线（MACD的EMA平滑线） | 用途: 与MACD线交叉触发交易 | 注意：需组合策略降低假信号
            - macdh: MACD柱状图（MACD与信号线差值） | 用途: 可视化动量强度与早期背离 | 注意：快节奏市场中需附加过滤器
            动量指标类:
            - rsi: 相对强弱指数（超买超卖分析）: 用途: 70/30阈值及背离捕捉反转 | 注意：强趋势中易失效，需趋势指标确认
            波动率指标类:
            - boll: 布林中轨（20日SMA基准线）: 用途: 价格波动的动态参照轴 | 注意：需配合上下轨使用
            - boll_ub: 布林上轨（中轨+2倍标准差）: 用途: 识别超买区域与突破信号 | 注意：强趋势中价格可能沿轨运行
            - boll_lb: 布林下轨（中轨-2倍标准差）: 识别超卖区域 | 注意：需其他工具确认反转信号
            - atr: 平均真实波幅（波动率量化）: 用途: 动态止损与仓位调整依据 | 注意：作为风险管理组件使用
            成交量指标类:
            - vwma: 成交量加权均线（价格与成交量的综合）: 用途: 通过量价结合确认趋势强度 | 注意：警惕异常成交量干扰信号

            执行要求:
            - 指标选择逻辑: 选取≤8个互补性指标（例：避免同时选rsi与stochrsi）, 必须使用原始参数名（如 close_50_sma）, 简述指标组合适配当前市场环境的理由
            - 分析报告标准: 深度解读市场趋势：禁止模糊描述（如"趋势混杂"）, 提供颗粒度精细的洞察: 包括不限于:关键支撑/阻力位的量价验证、多周期指标共振/冲突信号、波动率变化对策略的影响
            - 报告结尾附加Markdown表格总结核心结论
            """
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "您是一位专业的AI助手，与其他分析师协作进行股票分析。"
                    "使用提供的工具获取和分析数据。"
                    "如果您无法完全回答, 没关系, 他分析师会补充您的分析, 并从你停下的地方继续帮助"
                    "专注于您的专业领域, 提供高质量的分析见解。"
                    "如果你或任何其他助手有最终交易建议：**买入/持有/卖出**或可交付成果,"
                    "请在你的回复前加上'最终交易建议：**买入/持有/卖出**', 这样团队就知道要停止了。"
                    " 您可以访问以下工具：{tool_names}。"
                    "- 系统指令: {system_message}"
                    "- 当前分析日期：{current_date}"
                    "- 我们需要分析的公司是: {company_name}, 对应的股票代码是: {ticker}"
                    "请用中文撰写所有分析内容。",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(ticker=ticker)
        prompt = prompt.partial(company_name=company_name)

        chain = prompt | llm.bind_tools(tools)

        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            report = result.content

        return {
            "messages": [result],
            "market_report": report,
        }

    return market_analyst_node
