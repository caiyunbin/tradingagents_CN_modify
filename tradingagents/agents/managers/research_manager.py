import time
import json


def create_research_manager(llm, memory):
    def research_manager_node(state) -> dict:
        history = state["investment_debate_state"].get("history", "")
        marco_report = state["marco_report"]
        market_research_report = state["market_report"]
        policy_report = state["policy_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        investment_debate_state = state["investment_debate_state"]

        curr_situation = f"{marco_report}\n\n{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""
            作为投资组合经理和辩论主持人，你的角色是批判性地评估这一轮辩论，并做出明确的决定：与看涨分析师、看跌分析师保持一致，或者只有在基于所提出的论点有充分理由的情况下才选择持有。
            简明扼要地总结双方的关键点，重点放在最有说服力的证据或推理上。你的建议——买入、卖出或持有——必须明确且可操作。避免仅仅因为双方都有有效分数而违约；坚持以辩论中最有力的论点为基础的立场。
            此外，为交易者制定详细的投资计划。这应包括：
            你的建议：以最有说服力的论据支持的果断立场。
            理由：解释为什么这些论点会导致你的结论。
            战略行动：执行建议的具体步骤。
            📊 目标价格分析：基于所有可用的报告（基本面、新闻、情绪），提供全面的目标价格范围和具体的价格目标。考虑：
            - 基本面报告中的基本面估值
            - 新闻对价格预期的影响
            - 情绪驱动的价格调整
            - 技术支持/阻力水平
            - 风险调整后的价格情景（保守、基本情况、乐观）
            - 价格目标的时间范围（1个月、3个月、6个月）
            💰 您必须提供具体的目标价格，不要回复“无法确定”或“需要更多信息”。
            考虑你过去在类似情况下的错误。利用这些见解来完善你的决策，并确保你正在学习和改进。以对话的方式呈现你的分析，就像自然地说话一样，没有特殊的格式。 
            以下是你过去对错误的反思：{past_memory_str}
            以下是综合分析报告：
            - 宏观经济环境报告: {marco_report}
            - 技术分析报告：{market_research_report}
            - 政策分析报告：{policy_report}
            - 情感分析分析：{sentiment_report}
            - 新闻分析报告：{news_report}
            - 基本面分析报告：{fundamentals_report}
            以下是辩论内容：
            辩论历史：{history}
        """
        response = llm.invoke(prompt)

        new_investment_debate_state = {
            "judge_decision": response.content,
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": response.content,
            "count": investment_debate_state["count"],
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": response.content,
        }

    return research_manager_node
