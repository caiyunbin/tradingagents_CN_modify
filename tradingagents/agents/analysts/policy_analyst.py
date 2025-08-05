"""
政策分析师agent
"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage

def create_policy_analyst(llm, toolkit):
    def policy_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["stock_code"]
        company_name = state["company_of_interest"]

        tool_mapping = {
            "gov_stats": {
                "func": toolkit.get_gov_stats_data,
                "params": {
                    "page_range": 1,
                }
            },
            "cctv_news": {
                "func": toolkit.get_cctv_news_info,
                "params": {
                    "curr_date": current_date,
                    "look_back_days": 3,
                }
            },
            "mof_news": {
                "func": toolkit.get_mof_caizhengxinwen,
                "params": {
                    "page_range": 1,
                }
            },
            "mof_policies": {
                "func": toolkit.get_mof_zhengcefabu,
                "params": {
                    "page_range": 1,
                }
            },
            "sse_announcements": {
                "func": toolkit.get_sse_announcements,
                "params": {
                    "page_range": 1,
                }
            },
            "sse_supervision": {
                "func": toolkit.get_sse_supervision,
                "params": {
                    "page_range": 1,
                }
            },
            "szse_announcements": {
                "func": toolkit.get_szse_announcements,
                "params": {
                    "end_date": current_date,
                }
            }
        }

        # 预执行所有工具调用
        collected_data = {}
        for name, tool_info in tool_mapping.items():
            try:
                result = tool_info["func"](tool_info["params"])  # 带参数调用
                collected_data[name] = result
            except Exception as e:
                collected_data[name] = f"{name}数据获取失败: {str(e)}"
                print(f"政策工具 {name} 调用异常: {e}")

        # 构建结构化数据上下文
        data_context = (
            "## 政策与监管完整数据集\n"
            "### 宏观经济指标\n"
            f"- **国家统计局数据**: {collected_data['gov_stats']}\n\n"
            "### 权威媒体信息\n"
            f"- **央视新闻动态**: {collected_data['cctv_news']}\n\n"
            "### 财政部信息\n"
            f"- **财政新闻**: {collected_data['mof_news']}\n"
            f"- **政策发布**: {collected_data['mof_policies']}\n\n"
            "### 交易所监管\n"
            f"- **上交所公告**: {collected_data['sse_announcements']}\n"
            f"- **上交所监管信息**: {collected_data['sse_supervision']}\n"
            f"- **深交所公告**: {collected_data['szse_announcements']}"
        )

        data_context.replace("财政部微信财政部视频号财政部官方抖音号移动客户端Android下载移动客户端iphone下载", '')
        data_context.replace("分享到微信朋友圈x打开微信，点击底部的“发现”，使用“扫一扫”即可将网页分享至朋友圈。【大中小】【打印此页】【关闭窗口】网站地图联系我们主办单位：中华人民共和国财政部网站标识码：bm14000001京ICP备05002860号京公网安备11010202000006号技术支持：财政部信息网络中心中华人民共和国财政部版权所有，如需转载，请注明来源", "")


        # 系统指令
        system_message = SystemMessage(content=(
            "您是一名专业的中国国家级政策分析专家，与其他分析师(技术面分析师｜基本面分析师｜社媒舆情分析师｜宏观环境分析师｜新闻分析师)协作进行股票分析"
            f"你的任务是负责分析国家政策对目标公司{company_name}({ticker})股价的影响\n\n"
            "**协作机制**\n"
            "- 当出现交易建议(买入/持有/卖出)时在回复开头标注'最终交易建议：**<建议>**'\n"
            "**强制分析框架**\n"
            "1. **宏观经济指标映射**：锁定与公司业务关联度>60%的变量，标注传导路径\n"
            "2. **财政与产业政策解码**：量化资金类/制度类/监管类政策影响\n"
            "3. **监管动态风险预警**：建立监管关注矩阵并量化风险等级\n"
            "4. **政策落地进度追踪**：标注时效窗口与执行阶段\n\n"
            "**强制规范**\n"
            "- **仅使用给定的最新数据进行分析，禁止臆想和引入其他无关信息**\n"
            "- **每个结论必须标注数据来源**\n"
            "- 关键政策标注窗口期\n\n"
            "**数据集概览**\n"
            f"{data_context}\n\n"
            "**输出要求**：结构化Markdown报告，必须包含影响量化矩阵"
        ))
        human_message = HumanMessage(content=(
            f"当前日期：{current_date} | 分析对象：{company_name}({ticker})\n"
            "请生成包含完整维度的政策影响分析报告，末尾提供综合操作建议"
        ))

        prompt = ChatPromptTemplate.from_messages([system_message, human_message])

        chain = prompt | llm
        result = chain.invoke({})

        return {
            "messages": [result],
            "policy_report": result.content,
        }

    return policy_analyst_node