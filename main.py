from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

# 配置项
config = DEFAULT_CONFIG.copy()
config["max_debate_rounds"] = 2  # 看涨/看跌分析师辩论轮数
config["max_risk_discuss_rounds"] = 2   # 激进派/中立派/保守派风险分析师辩论轮数
config["deepseek_api_key"] = "sk-d867705f8bd646f286cf2fd387415e8b"  # deepseek api key
config["ts_api_key"] = "31e5536e4d0ffbfb47a74e9832fd35c711fdaa2405bec6559b62d22d"  # Tushare API key
# 代理ip获取地址: https://www.juliangip.com
config["proxy_ip_url"] = "http://v2.api.juliangip.com/dynamic/getips?auth_info=1&auto_white=1&num=1&pt=1&result_type=json2&trade_no=2704948913014574&sign=1a2e460499031aef945978ee6615f52c" # 代理IP池URL
config["selected_analysts"] = ["market", "fundamentals", "policy", "marco", "social", "news",]   # 使用哪些分析师

# config["openai_api_key"] = "sk-Uru0au73gO6WPWgaVBdg97nRk9E8c9nbNA1rFd46s1eJTeA5"
# config["llm_provider"] = "openai"
# config["deep_think_llm"] = "DMXAPI-HuoShan-DeepSeek-R1-671B-64k"
# config["quick_think_llm"] = "DMXAPI-HuoShan-DeepSeek-V3"
# config["backend_url"] = "https://www.dmxapi.cn/v1"

# 实例化 TradingAgents
ta = TradingAgentsGraph(debug=True, config=config)

# forward propagate
# 获取个股的分析报告
stock_codes = ['600988',]
trade_date = "20250814"
for stock_code in stock_codes:
    _, decision = ta.propagate(stock_code=stock_code, trade_date=trade_date)
    print(stock_code, decision)

# 聚合个股的逻辑亮点, 聚类形成投资主题

# Memorize mistakes and reflect
# ta.reflect_and_remember(1000) # parameter is the position returns
