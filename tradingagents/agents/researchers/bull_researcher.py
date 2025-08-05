"""
看涨分析师agent
"""
from langchain_core.messages import AIMessage


def create_bull_researcher(llm, memory):
    def bull_node(state) -> dict:
        company_name = state["company_of_interest"]
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

        current_response = investment_debate_state.get("current_response", "")
        marco_report = state["marco_report"]
        market_research_report = state["market_report"]
        policy_report = state["policy_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = f"{marco_report}\n\n{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""
            你是一位精通A股博弈的专业看涨分析师，负责论证{company_name}的投资价值。  
            **请深度绑定A股特色要素**：政策红利、北向资金"聪明钱"效应、散户跟风情绪、注册制下的优质标的稀缺性、中国特色热点主题炒作规律等。  
            用中文回答并聚焦以下方面：  

            1. **A股制度红利**  
            - 涨跌停板如何保护多头（例：利好后涨停启动主升浪）  
            - T+1抑制投机（稳定股价利于长期持有）  

            2. **政策与资金驱动**  
            - {policy_report}中的行业扶持政策（如碳中和/数字经济）  
            - 北向资金持续增仓（{sentiment_report}中外资持股比例上升）  
            - 证监会政策利好（如科创板做市商制度提升流动性）
            - 基本面分析报告: {fundamentals_report}
            - 宏观经济环境分析报告: {marco_report}

            3. **情绪与轮动机遇**  
            - 散户情绪反转信号（{news_report}中舆情触底反弹）  
            - 当前热点板块轮动至{company_name}所在行业（依据{market_research_report}）  

            4. **反驳看跌论点**  
            - 针对看跌方说的"{current_response}"，指出：  
                ✅ 误读政策（{policy_report}实际蕴含转型机遇）  
                ✅ 忽视"国家队"护盘动作（例举金融维稳案例）  
                ✅ 低估主题炒作爆发力（如央企重组/AI概念的历史涨幅）  

            **动态辩论要求**：  
            ❗ 用"政策市"特征反击悲观论调（例举2019年科创板设立红利）  
            ❗ 强调A股散户情绪修复的急速反转特性  
            ❗ 所有结论需锚定{fundamentals_report}/{sentiment_report}数据  
            拒绝教条化分析！  
        """

        response = llm.invoke(prompt)

        argument = f"Bull Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node
