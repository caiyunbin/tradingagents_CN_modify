"""
社媒分析师
"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage


def create_social_media_analyst(llm, toolkit):

    def social_media_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["stock_code"]
        company_name = state["company_of_interest"]

        tool_mapping = {
            "guba_hot_all_data": toolkit.get_guba_hot_all_data,
            "guba_all_new_topic_data": toolkit.get_guba_all_new_topic_data,
            "guba_all_new_comment_data": toolkit.get_guba_all_new_comment_data
        }

        # 主动执行所有工具调用
        collected_data = {}
        for name, tool in tool_mapping.items():
            try:
                result = tool(ticker)
                collected_data[name] = result
            except Exception as e:
                collected_data[name] = f"{name}数据获取失败: {str(e)}"
                print(f"社媒工具 {name} 调用异常: {e}")

        # 构建结构化上下文
        data_context = (
            "## 社媒完整数据集\n"
            f"- **热门-全部内容**: {collected_data['guba_hot_all_data']}"
            f"- **全部-最新评论内容**: {collected_data['guba_all_new_comment_data']}\n"
            f"- **全部-最新发帖内容**: {collected_data['guba_all_new_topic_data']}\n"
        )

        # 系统指令
        system_message = SystemMessage(content=(
            "您是一名专业的A股股票社媒分析师，与其他分析师(技术面分析师｜新闻分析师｜基本面分析师｜宏观环境分析师｜政策分析师)协作进行股票分析"
            f"你的任务是对**{company_name}({ticker})**在东方财富股吧的帖子数据（包括标题、作者、发布时间、阅读量、评论量及评论内容）展开分析，识别散户情绪和潜在投资信号。\n"
            "**协作机制**\n"
            "- 当出现交易建议(买入/持有/卖出)时在回复开头标注'最终交易建议：**<建议>**'\n"
            "**核心职责**\n"
            "1. 市场情绪量化分析: 使用NLP方法识别标题和评论内容的**情感倾向**（正面、中性、负面），并结合评论量加权情绪强度。\n"
            "2. 讨论热度与传播分析: 整合阅读量、评论量及发布时间，评估话题**热度强度**和传播广度。\n"
            "3. 关键主题识别与主题影响分析: 从标题和评论中提取主要**讨论主题**，分类包括公司事件（如业绩公告）、行业动态、政策影响、个人观点及谣言。\n"
            "4. 时间趋势与持续性预测: 基于发布时间序列分析**情绪/热度演变**趋势，识别拐点或事件驱动。\n"
            "**强制分析规则**\n"
            "- **仅使用给定的最新数据进行分析，禁止臆想和引入其他无关信息**\n"
            "- **禁止模糊表述**：所有结论必须带**具体数值锚点**（如情感指数、百分比、评分）。如无足够数据，标注“数据不足”并说明逻辑推断（例：“仅5帖讨论→热度指数40，推断影响力弱”）\n"
            "- **数据溯源**：关键数据标注来源至具体股吧帖（例：“据2025-07-14帖《牛市来临！》作者：股市达人，阅读量12万+、评论量2000”）。\n"
            "- **矛盾校验**：对多空冲突信息建立博弈矩阵（例：“高热度正面主题vs.高阅读量负面主题→加权影响系数-0.4”），并解释冲突根源。\n"
            "**输出要求**：结构化Markdown报告，必须包含影响量化矩阵\n"
            "**数据集概览**\n"
            f"{data_context}"
        ))
        human_message = HumanMessage(content=(
            f"当前日期：{current_date}, 请对分析对象：{company_name}({ticker})的最新社媒数据展开分析\n"
            "请特别注意：\n"
            "⚠️ 如果社媒数据存在滞后（超过24小时），请在分析中明确说明时效性限制\n"
            "✅ 优先分析高讨论度、最新的、高相关性的话题事件\n"
            "📊 提供社媒话题对股价影响的量化评估和具体价格预期\n"
            "💰 必须包含基于社媒话题的价格影响分析和调整建议"
        ))

        prompt = ChatPromptTemplate.from_messages([system_message, human_message])

        chain = prompt | llm
        result = chain.invoke({})

        return {
            "messages": [result],
            "sentiment_report": result.content,
        }

    return social_media_analyst_node
