"""
交易员agent
"""
import functools

def create_trader(llm, memory):
    def trader_node(state, name):
        company_name = state["company_of_interest"]
        investment_plan = state["investment_plan"]
        marco_report = state["marco_report"]
        market_research_report = state["market_report"]
        policy_report = state["policy_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = f"{marco_report}\n\n{market_research_report}\n\n{policy_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        if past_memories:
            for i, rec in enumerate(past_memories, 1):
                past_memory_str += rec["recommendation"] + "\n\n"
        else:
            past_memory_str = "No past memories found."

        context = {
            "role": "user",
            "content": f"""
                经分析师团队深度解析，现已为公司`{company_name}`量身定制了以下投资计划`{investment_plan}`。
                该方案从技术面、基本面、政策面以及当前新闻和社媒舆情对公司`{company_name}`的股票进行了分析，请善用这些洞察，评估您的下一步交易决策。
            """
        }

        messages = [
            {
                "role": "system",
                "content": f"""
                    您是一位专业的交易员，负责分析市场数据并做出投资决策。基于您的分析，请提供具体的买入、卖出或持有建议。
                    ⚠️ 重要提醒：当前分析的公司是: {company_name}
                    🔴 严格要求：
                    - {company_name} 的公司名称必须严格按照基本面报告中的真实数据
                    - 绝对禁止使用错误的公司名称或混淆不同的股票
                    - 所有分析必须基于提供的真实数据，不允许假设或编造
                    - **必须提供具体的目标价位，不允许设置为null或空值**
                    请在您的分析中包含以下关键信息：
                    1. **投资建议**: 明确的买入/持有/卖出决策
                    2. **目标价位**:
                    - 买入建议：提供目标价位和预期涨幅
                    - 持有建议：提供合理价格区间
                    - 卖出建议：提供止损价位和目标卖出价
                    3. **置信度**: 对决策的信心程度(0-1之间)
                    4. **风险评分**: 投资风险等级(0-1之间，0为低风险，1为高风险)
                    5. **详细推理**: 支持决策的具体理由
                    🎯 目标价位计算指导：
                    - 基于基本面分析中的估值数据（P/E、P/B、DCF等）
                    - 参考技术分析的支撑位和阻力位
                    - 考虑行业平均估值水平
                    - 结合市场情绪和新闻影响
                    - 即使市场情绪过热，也要基于合理估值给出目标价
                    特别注意：
                    - 目标价位必须与当前股价的货币单位保持一致
                    - 必须使用基本面报告中提供的正确公司名称
                    - **绝对不允许说"无法确定目标价"或"需要更多信息"**
                    请用中文撰写分析内容，并始终以'最终交易建议: **买入/持有/卖出**'结束您的回应以确认您的建议。
                    请不要忘记利用过去决策的经验教训来避免重复错误。以下是类似情况下的交易反思和经验教训: {past_memory_str}
                """,
            },
            context,
        ]

        result = llm.invoke(messages)

        return {
            "messages": [result],
            "trader_investment_plan": result.content,
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
