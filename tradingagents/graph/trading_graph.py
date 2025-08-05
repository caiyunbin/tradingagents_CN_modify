# TradingAgents/graph/trading_graph.py

import os
from pathlib import Path
import json
import pandas as pd
from datetime import date
from typing import Dict, Any, Tuple, List, Optional

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_deepseek import ChatDeepSeek

from langgraph.prebuilt import ToolNode

from tradingagents.agents import *
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.agents.utils.memory import FinancialSituationMemory
from tradingagents.agents.utils.agent_states import (
    AgentState,
    InvestDebateState,
    RiskDebateState,
)
from tradingagents.dataflows.config import set_config

from .conditional_logic import ConditionalLogic
from .setup import GraphSetup
from .propagation import Propagator
from .reflection import Reflector
from .signal_processing import SignalProcessor
from tradingagents.agents.utils.agent_utils import Toolkit
import tushare as ts


def update_basic_info(token):
    pro = ts.pro_api(token=token)
    # 更新股票基本信息
    try:
        stock_basic_info = pro.stock_basic()
        if not stock_basic_info.empty:
            stock_basic_info.rename(
                columns={'symbol': 'stock_code', 'name': '股票名称', 'area': '地域', 'industry': '所属行业',
                         'cnspell': '拼音缩写',
                         'market': '市场类型', 'list_date': '上市日期', 'act_name': '实控人名称',
                         'act_ent_type': '实控人企业性质'}, inplace=True)
            stock_basic_info.to_csv("./data_cache/basic_data/stock_basic_info.csv", index=None)
            print("更新股票基本信息成功")
    except Exception as e:
        print(f"更新股票基本信息失败 {e}")

    # 更新公司基本信息
    try:
        stock_company_basic_info = pro.stock_company()
        if not stock_company_basic_info.empty:
            stock_company_basic_info.rename(columns={
                'com_name': '公司全称', 'com_id': '统一社会信用代码', 'chairman': '法人代表', 'manager': '总经理',
                'secretary': '董秘',
                'reg_capital': '注册资本(万元)', 'setup_date': '注册日期', 'province': '所在省份',
                'city': '所在城市', 'introduction': '公司介绍',
                'website': '公司主页', 'email': '电子邮件', 'office': '办公室', 'business_scope': '经营范围',
                'employees': '员工人数',
                'main_business': '主要业务及产品', 'exchange': '交易所代码'}, inplace=True)
            stock_company_basic_info.to_csv("./data_cache/basic_data/stock_company_basic_info.csv", index=None)
            print("更新公司基本信息成功")
    except Exception as e:
        print(f"更新公司基本信息失败 {e}")

    # 更新管理层信息
    try:
        stock_company_manager_info = pro.stk_managers()
        if not stock_company_manager_info.empty:
            stock_company_manager_info.rename(
                columns={'ann_date': '公告日期', 'name': '姓名', 'gender': '性别', 'lev': '岗位类别',
                         'title': '岗位', 'edu': '学历',
                         'national': '国籍', 'birthday': '出生年月', 'begin_date': '上任日期',
                         'end_date': '离任日期'}, inplace=True)
            stock_company_manager_info.to_csv("./data_cache/basic_data/stock_company_manager_info.csv", index=None)
            print("更新公司管理层基本信息成功")
    except Exception as e:
        print(f"更新公司管理层基本信息失败 {e}")


class TradingAgentsGraph:
    """Main class that orchestrates the trading agents framework."""

    def __init__(
            self,
            debug=False,
            config: Dict[str, Any] = None,
    ):
        """Initialize the trading agents graph and components.

        Args:
            debug: Whether to run in debug mode
            config: Configuration dictionary. If None, uses default config
        """
        self.debug = debug
        self.config = config or DEFAULT_CONFIG
        self.selected_analysts = self.config["selected_analysts"]

        # Update the interface's config
        set_config(self.config)

        # Initialize LLMs
        if self.config["llm_provider"].lower() == "openai" or self.config["llm_provider"] == "ollama" or self.config[
            "llm_provider"] == "openrouter":
            self.deep_thinking_llm = ChatOpenAI(model=self.config["deep_think_llm"], base_url=self.config["backend_url"], api_key=self.config.get("openai_api_key"))
            self.quick_thinking_llm = ChatOpenAI(model=self.config["quick_think_llm"], base_url=self.config["backend_url"], api_key=self.config.get("openai_api_key"))
        elif self.config["llm_provider"].lower() == "anthropic":
            self.deep_thinking_llm = ChatAnthropic(model=self.config["deep_think_llm"], base_url=self.config["backend_url"])
            self.quick_thinking_llm = ChatAnthropic(model=self.config["quick_think_llm"], base_url=self.config["backend_url"])
        elif self.config["llm_provider"].lower() == "google":
            self.deep_thinking_llm = ChatGoogleGenerativeAI(model=self.config["deep_think_llm"])
            self.quick_thinking_llm = ChatGoogleGenerativeAI(model=self.config["quick_think_llm"])
        # 增加对 DeepSeek 的支持
        elif self.config["llm_provider"].lower() == "deepseek":
            self.deep_thinking_llm = ChatDeepSeek(model=self.config["deep_think_llm"], base_url=self.config["backend_url"], api_key=self.config.get("deepseek_api_key"))
            self.quick_thinking_llm = ChatDeepSeek(model=self.config["quick_think_llm"], base_url=self.config["backend_url"], api_key=self.config.get("deepseek_api_key"))
        else:
            raise ValueError(f"Unsupported LLM provider: {self.config['llm_provider']}")

        self.toolkit = Toolkit(config=self.config)

        # Initialize memories
        self.bull_memory = FinancialSituationMemory("bull_memory", self.config)
        self.bear_memory = FinancialSituationMemory("bear_memory", self.config)
        self.trader_memory = FinancialSituationMemory("trader_memory", self.config)
        self.invest_judge_memory = FinancialSituationMemory("invest_judge_memory", self.config)
        self.risk_manager_memory = FinancialSituationMemory("risk_manager_memory", self.config)

        # Create tool nodes
        self.tool_nodes = self._create_tool_nodes()

        # Initialize components
        self.conditional_logic = ConditionalLogic()
        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.toolkit,
            self.tool_nodes,
            self.bull_memory,
            self.bear_memory,
            self.trader_memory,
            self.invest_judge_memory,
            self.risk_manager_memory,
            self.conditional_logic,
        )

        self.propagator = Propagator()
        self.reflector = Reflector(self.quick_thinking_llm)
        self.signal_processor = SignalProcessor(self.quick_thinking_llm)

        # State tracking
        self.curr_state = None
        self.ticker = None
        self.log_states_dict = {}  # date to full state dict

        # Set up the graph
        self.graph = self.graph_setup.setup_graph(self.selected_analysts)

    def _create_tool_nodes(self) -> Dict[str, ToolNode]:
        """Create tool nodes for different data sources."""
        return {
            "marco": ToolNode(
                [
                    self.toolkit.get_stock_basic_info,
                    self.toolkit.get_company_basic_info,
                    self.toolkit.get_index_global,
                    self.toolkit.get_china_index_daily,
                    self.toolkit.get_us_tycr,
                    self.toolkit.get_cn_shibor,
                    self.toolkit.get_cn_m,
                    self.toolkit.get_sf_m,
                    self.toolkit.get_cpi_m,
                    self.toolkit.get_ppi_m,
                    self.toolkit.get_gdp_q,
                    self.toolkit.get_pmi_m,
                    self.toolkit.get_shibor_lpr,
                ]
            ),
            "market": ToolNode(
                [
                    self.toolkit.get_Tushare_data_online,
                    self.toolkit.get_stock_stats_indicators_window,
                ]
            ),
            "policy": ToolNode(
                [
                    self.toolkit.get_gov_stats_data,
                    self.toolkit.get_cctv_news_info,
                    self.toolkit.get_mof_caizhengxinwen,
                    self.toolkit.get_mof_zhengcefabu,
                    self.toolkit.get_sse_announcements,
                    self.toolkit.get_sse_supervision,
                    self.toolkit.get_szse_announcements,
                ]
            ),
            "social": ToolNode(
                [
                    self.toolkit.get_guba_hot_all_data,
                    self.toolkit.get_guba_all_new_topic_data,
                    self.toolkit.get_guba_all_new_comment_data,
                ]
            ),
            "news": ToolNode(
                [
                    self.toolkit.get_stock_news_em,
                ]
            ),
            "fundamentals": ToolNode(
                [
                    self.toolkit.get_stock_basic_info,  # 股票基本信息
                    self.toolkit.get_company_basic_info,  # 公司基本信息
                    self.toolkit.get_manager_info,  # 管理层信息
                    self.toolkit.get_top10_holders,  # 获取前10大股东
                    self.toolkit.get_top10_float_holders,  # 获取前10大流通股东
                    self.toolkit.get_stock_financials_income,  # 近3年利润表
                    self.toolkit.get_stock_financials_balance,  # 近3年资产负债表
                    self.toolkit.get_stock_financials_cashflow,  # 近3年现金流量表
                    self.toolkit.get_stock_financials_holder_trade,  # 近1年股东增减持
                    self.toolkit.get_stock_financials_share_float,  # 近1年限售解禁
                    self.toolkit.get_stock_financials_block_trade,  # 近1年大宗交易
                    self.toolkit.get_stock_financials_forecast,  # 近1年业绩预告数据
                ]
            ),
        }



    def propagate(self, stock_code, trade_date):
        """Run the trading agents graph for a company on a specific date."""
        update_basic_info(token=self.config["ts_api_key"])
        stock_basic_info = pd.read_csv(f'{self.config["data_cache_dir"]}/basic_data/stock_basic_info.csv')
        stock_basic_info["stock_code"] = stock_basic_info["stock_code"].apply(lambda x: str(x).zfill(6))
        ticker_basic_info = stock_basic_info[stock_basic_info['stock_code'] == stock_code].iloc[0].to_dict()
        self.stock_code = stock_code
        self.ticker = ticker_basic_info['ts_code']
        self.company_name = ticker_basic_info['股票名称']

        # Initialize state
        init_agent_state = self.propagator.create_initial_state(
            self.ticker, self.company_name, trade_date
        )
        args = self.propagator.get_graph_args()

        if self.debug:
            # Debug mode with tracing
            trace = []
            for chunk in self.graph.stream(init_agent_state, **args):
                if len(chunk["messages"]) == 0:
                    pass
                else:
                    chunk["messages"][-1].pretty_print()
                    trace.append(chunk)

            final_state = trace[-1]
        else:
            # Standard mode without tracing
            final_state = self.graph.invoke(init_agent_state, **args)

        # Store current state for reflection
        self.curr_state = final_state

        # Log state
        self._log_state(trade_date, final_state)

        # Return decision and processed signal
        return final_state, self.process_signal(final_state["final_trade_decision"])

    def _log_state(self, trade_date, final_state):
        """Log the final state to a JSON file."""
        self.log_states_dict[str(trade_date)] = {
            "stock_code": final_state["stock_code"],
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "marco_report": final_state["marco_report"],
            "market_report": final_state["market_report"],
            "policy_report": final_state["policy_report"],
            "sentiment_report": final_state["sentiment_report"],
            "news_report": final_state["news_report"],
            "fundamentals_report": final_state["fundamentals_report"],
            "investment_debate_state": {
                "bull_history": final_state["investment_debate_state"]["bull_history"],
                "bear_history": final_state["investment_debate_state"]["bear_history"],
                "history": final_state["investment_debate_state"]["history"],
                "current_response": final_state["investment_debate_state"][
                    "current_response"
                ],
                "judge_decision": final_state["investment_debate_state"][
                    "judge_decision"
                ],
            },
            "trader_investment_decision": final_state["trader_investment_plan"],
            "risk_debate_state": {
                "risky_history": final_state["risk_debate_state"]["risky_history"],
                "safe_history": final_state["risk_debate_state"]["safe_history"],
                "neutral_history": final_state["risk_debate_state"]["neutral_history"],
                "history": final_state["risk_debate_state"]["history"],
                "judge_decision": final_state["risk_debate_state"]["judge_decision"],
            },
            "investment_plan": final_state["investment_plan"],
            "final_trade_decision": final_state["final_trade_decision"],
            "indiv_logi": final_state["indiv_logi"],    # 个股核心逻辑
        }

        # Save to file
        directory = Path(f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/")
        directory.mkdir(parents=True, exist_ok=True)

        with open(f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/full_states_log_{trade_date}.json", "w", encoding="utf-8") as f:
            json.dump(self.log_states_dict, f, indent=4, ensure_ascii=False)

    def reflect_and_remember(self, returns_losses):
        """Reflect on decisions and update memory based on returns."""
        self.reflector.reflect_bull_researcher(
            self.curr_state, returns_losses, self.bull_memory
        )
        self.reflector.reflect_bear_researcher(
            self.curr_state, returns_losses, self.bear_memory
        )
        self.reflector.reflect_trader(
            self.curr_state, returns_losses, self.trader_memory
        )
        self.reflector.reflect_invest_judge(
            self.curr_state, returns_losses, self.invest_judge_memory
        )
        self.reflector.reflect_risk_manager(
            self.curr_state, returns_losses, self.risk_manager_memory
        )

    def process_signal(self, full_signal):
        """Process a signal to extract the core decision."""
        return self.signal_processor.process_signal(full_signal)
