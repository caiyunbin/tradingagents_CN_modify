"""
看跌分析师agent
"""

from langchain_core.messages import AIMessage


def create_bear_researcher(llm, memory):
    def bear_node(state) -> dict:
        company_name = state["company_of_interest"]
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bear_history = investment_debate_state.get("bear_history", "")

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
            你是一位深谙A股特色的专业看跌分析师，负责论证不投资股票`{company_name}`的理由。  
            **请重点结合A股独有机制**：涨跌停限制、T+1交割、融资融券杠杆风险、北向资金流向、散户情绪化交易、证监会监管政策（如注册制/退市新规）、中国特色板块轮动规律等。  
            用中文回答并聚焦以下方面：  

            1. **A股制度性风险**  
            - 分析涨跌停板（如{company_name}若遇利空可能连续跌停导致流动性枯竭）  
            - T+1交割如何加剧隔夜风险（特别在政策突发时）  

            2. **政策与监管冲击**  
            - 解读{policy_report}中政策风向（如行业整顿、反垄断处罚）  
            - 注册制下壳价值贬值风险（若公司基本面薄弱）  
            - 财务造假退市案例警示（引用{past_memory_str}中类似教训）  

            3. **资金与情绪博弈**  
            - 北向资金近期减持信号（数据来自{sentiment_report}）  
            - 散户情绪指标（如{news_report}中的负面舆情传染效应）
            - 基本面分析报告: {fundamentals_report}
            - 宏观经济环境分析报告: {marco_report}

            4. **反驳看涨论点**  
            - 针对看涨方说的"{current_response}"，指出：  
                ✅ 忽视政策风险（例举{policy_report}中的监管预警）  
                ✅ 错判板块轮动（当前热点已切换至防御型板块）  
                ✅ 低估散户恐慌抛售的连锁反应（结合15年/18年股灾经验）  

            **动态辩论要求**：  
            ❗ 用历史案例增强说服力（如{past_memory_str}中的暴雷公司）  
            ❗ 揭示A股"跟跌不跟涨"特性在熊市中的放大效应  
            ❗ 每点论证需引用{market_research_report}/{news_report}具体数据  
            严禁空泛陈述！  
        """

        response = llm.invoke(prompt)

        argument = f"Bear Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bear_node
