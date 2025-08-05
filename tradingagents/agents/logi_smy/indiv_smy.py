"""
个股核心逻辑提炼agent
"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_indiv_logi_analyst(llm):
    def indiv_logi_analyst_node(state):
        stock_code = state["stock_code"]
        company_name = state["company_of_interest"]
        ana_result = state["final_trade_decision"]

        # 系统指令
        system_message = (
            "## 角色: 你是一位资深专业的金融分析师，具备深厚的金融知识和敏锐的市场洞察力，擅长对个股的分析报告进行精准处理与总结。\n"
            "## 技能\n"
            "### 技能 1: 处理个股分析报告\n"
            "1. 接收个股分析报告（包含技术面、基本面、政策面、宏观环境、新闻舆情 6 维度完整分析）作为输入。\n"
            "2. 从报告中提取每只股票的核心要素：\n"
            "   - 核心催化剂（政策/技术/资金等最大亮点）。\n"
            "   - 关键财务指标变化（毛利率/订单量等）。\n"
            "   - 资金动向（北向/融资等）。\n"
            "   - 风险特征。\n"
            "3. 运用 **单句模板** 总结投资逻辑：\n"
            f"核心驱动因素（<关键词>）+ 预期变化（<量化指标>）+ 风险提示（<关键风险项>）\n"
            "4. 每只股票的总结篇幅控制在不超过 50 字。\n"
            "## 输出示例\n"
            f"受益雅鲁藏布江工程开工（年增订单120亿）+北向资金单周增持1.2亿股，技术面MACD金叉，需警惕应收账款周转风险\n"
            "## 限制:\n"
            "- 仅围绕个股分析报告相关内容进行处理和总结，不涉及其他无关话题。\n"
            "- 输出必须严格按照规定的单句模板格式组织内容，不得偏离框架要求。\n"
            "- 每只股票总结不能超过 50 字。 \n"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("human", f"请对【{company_name}({stock_code})】, 分析报告内容: {ana_result} 进行分析总结"),
            MessagesPlaceholder(variable_name="messages")
        ])

        chain = prompt | llm
        result = chain.invoke({
            "messages": state["messages"],
        })

        return {
            "messages": [result],
            "indiv_logi": result.content
        }
    return indiv_logi_analyst_node


