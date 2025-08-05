from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from typing import List
from typing import Annotated
from langchain_core.messages import RemoveMessage
from langchain_core.tools import tool
from datetime import date, timedelta, datetime
import functools
import pandas as pd
import os
import tradingagents.dataflows.technical_data_utils as technical_data_utils
import tradingagents.dataflows.policy_data_utils as policy_data_utils
import tradingagents.dataflows.fundamental_data_utils as fundamental_data_utils
import tradingagents.dataflows.social_data_utils as social_data_utils
import tradingagents.dataflows.news_data_utils as news_data_utils
import tradingagents.dataflows.marco_env_data_utils as marco_env_data_utils
from tradingagents.default_config import DEFAULT_CONFIG
from langchain_core.messages import HumanMessage


def create_msg_delete():
    def delete_messages(state):
        """Clear messages and add placeholder for Anthropic compatibility"""
        messages = state["messages"]

        # Remove all messages
        removal_operations = [RemoveMessage(id=m.id) for m in messages]

        # Add a minimal placeholder message
        placeholder = HumanMessage(content="Continue")

        return {"messages": removal_operations + [placeholder]}

    return delete_messages


class Toolkit:
    _config = DEFAULT_CONFIG.copy()

    @classmethod
    def update_config(cls, config):
        """Update the class-level configuration."""
        cls._config.update(config)

    @property
    def config(self):
        """Access the configuration."""
        return self._config

    def __init__(self, config=None):
        if config:
            self.update_config(config)


    @staticmethod
    @tool
    def get_Tushare_data_online(
            symbol: Annotated[str, "ticker symbol of the company"],
            start_date: Annotated[str, "Start date in yyyymmdd format"],
            end_date: Annotated[str, "End date in yyyymmdd format"],
    ) -> str:
        """
        Retrieve the stock price data for a given ticker symbol from AKShare.
        Args:
            symbol (str): Ticker symbol of the company, e.g. 600519.SH, 000001.SZ
            start_date (str): Start date in yyyymmdd format
            end_date (str): End date in yyyymmdd format
        Returns:
            str: A formatted dataframe containing the stock price data for the specified ticker symbol in the specified date range.
        """

        result_data = technical_data_utils.get_Tushare_data_online(symbol, start_date, end_date)

        return result_data

    @staticmethod
    @tool
    def get_stock_stats_indicators_window(
            symbol: Annotated[str, "ticker symbol of the company"],
            indicator: Annotated[
                str, "technical indicator to get the analysis and report of"
            ],
            curr_date: Annotated[
                str, "The current trading date you are trading on, YYYY-mm-dd"
            ],
            look_back_days: Annotated[int, "how many days to look back"] = 30,
    ) -> str:
        """
                Retrieve stock stats indicators for a given ticker symbol and indicator.
                Args:
                    symbol (str): Ticker symbol of the company, e.g. AAPL, TSM
                    indicator (str): Technical indicator to get the analysis and report of
                    curr_date (str): The current trading date you are trading on, YYYY-mm-dd
                    look_back_days (int): How many days to look back, default is 30
                Returns:
                    str: A formatted dataframe containing the stock stats indicators for the specified ticker symbol and indicator.
                """

        result_stockstats = technical_data_utils.get_stock_stats_indicators_window(
            symbol, indicator, curr_date, look_back_days
        )

        return result_stockstats

    @staticmethod
    @tool
    def get_gov_stats_data(page_range: Annotated[int, "Page range to fetch government statistics data"] = 1):
        """
        Fetch government statistics data from the specified page index.
        Args:
            page_range (int): Page range to fetch government statistics data
        Returns:
            str: A formatted string containing the government statistics data from the specified page index.
        """

        gov_stats_data = policy_data_utils.get_gov_stats_data(page_range)

        return gov_stats_data

    @staticmethod
    @tool
    def get_cctv_news_info(curr_date: Annotated[str, "Current date in yyyymmdd format"],
                           look_back_days: Annotated[int, "How many days to look back"] = 3):
        """
        Retrieve the latest news from CCTV on a given date.
        Args:
            curr_date (str): Current date in yyyymmdd format
        Returns:
            str: A formatted string containing the latest news from CCTV on the given date.
        """

        cctv_news_info = policy_data_utils.get_cctv_news_info(curr_date, look_back_days)

        return cctv_news_info

    @staticmethod
    @tool
    def get_mof_caizhengxinwen(page_range: Annotated[int, "Page range to fetch Ministry of Finance news"] = 1):
        """
        Fetch Ministry of Finance news data from the specified page index.
        Args:
            page_range (int): Page range to fetch Ministry of Finance news data
        Returns:
            str: A formatted string containing the Ministry of Finance news data from the specified page index.
        """

        mof_caizhengxinwen = policy_data_utils.get_mof_caizhengxinwen(page_range)

        return mof_caizhengxinwen

    @staticmethod
    @tool
    def get_mof_zhengcefabu(page_range: Annotated[int, "Page range to fetch Ministry of Finance policy releases"] = 1):
        """
        Fetch Ministry of Finance policy releases data from the specified page index.
        Args:
            page_range (int): Page range to fetch Ministry of Finance policy releases data
        Returns:
            str: A formatted string containing the Ministry of Finance policy releases data from the specified page index.
        """

        mof_zhengcefabu = policy_data_utils.get_mof_zhengcefabu(page_range)

        return mof_zhengcefabu

    @staticmethod
    @tool
    def get_sse_announcements(
            page_range: Annotated[int, "Page range to fetch Shanghai Stock Exchange announcements"] = 1):
        """
        Fetch Shanghai Stock Exchange announcements data from the specified page index.
        Args:
            page_range (int): Page range to fetch Shanghai Stock Exchange announcements data
        Returns:
            str: A formatted string containing the Shanghai Stock Exchange announcements data from the specified page index.
        """

        sse_announcements = policy_data_utils.get_sse_announcements(page_range)

        return sse_announcements

    @staticmethod
    @tool
    def get_sse_supervision(
            page_range: Annotated[int, "Page range to fetch Shanghai Stock Exchange supervision data"] = 1):
        """
        Fetch Shanghai Stock Exchange supervision data from the specified page index.
        Args:
            page_range (int): Page range to fetch Shanghai Stock Exchange supervision data
        Returns:
            str: A formatted string containing the Shanghai Stock Exchange supervision data from the specified page index.
        """

        sse_supervision = policy_data_utils.get_sse_supervision(page_range)

        return sse_supervision

    @staticmethod
    @tool
    def get_szse_announcements(end_date: Annotated[str, "End date in yyyymmdd format"]):
        """
        Fetch Shenzhen Stock Exchange announcements data from the specified page index.
        Args:
            end_date (str): End date in yyyymmdd format to fetch announcements data
        Returns:
            str: A formatted string containing the Shenzhen Stock Exchange announcements data from the specified page index.
        """

        szse_announcements = policy_data_utils.get_szse_announcements(end_date)

        return szse_announcements

    @staticmethod
    @tool
    def get_stock_basic_info(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve stock basic information about a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the basic information about the stock.
        """

        return fundamental_data_utils.get_stock_basic_info(stock_code)

    @staticmethod
    @tool
    def get_company_basic_info(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve company basic information about a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the basic information about the company.
        """
        return fundamental_data_utils.get_company_basic_info(stock_code)

    @staticmethod
    @tool
    def get_manager_info(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve company manager information about a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the manager information about the company.
        """
        return fundamental_data_utils.get_manager_info(stock_code)

    @staticmethod
    @tool
    def get_top10_holders(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve stock top10 holders information about a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the top10 holders information about the stock.
        """
        return fundamental_data_utils.get_top10_holders(stock_code)

    @staticmethod
    @tool
    def get_top10_float_holders(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve stock top10 float holders information about a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the top10 float holders information about the stock.
        """
        return fundamental_data_utils.get_top10_float_holders(stock_code)

    @staticmethod
    @tool
    def get_stock_financials_income(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data of income for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data of income for the stock.
        """
        return fundamental_data_utils.get_stock_financials_income(stock_code)

    @staticmethod
    @tool
    def get_stock_financials_balance(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data of balance for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data of balance for the stock.
        """
        return fundamental_data_utils.get_stock_financials_balance(stock_code)

    @staticmethod
    @tool
    def get_stock_financials_cashflow(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data of cashflow for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data of cashflow for the stock.
        """
        return fundamental_data_utils.get_stock_financials_cashflow(stock_code)

    @staticmethod
    @tool
    def get_stock_financials_holder_trade(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data of holder trade for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data of holder trade for the stock.
        """
        return fundamental_data_utils.get_stock_financials_holder_trade(stock_code)

    @staticmethod
    @tool
    def get_stock_financials_share_float(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data of share float for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data of share float for the stock.
        """
        return fundamental_data_utils.get_stock_financials_share_float(stock_code)

    @staticmethod
    @tool
    def get_stock_financials_block_trade(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data of block trade for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data of block trade for the stock.
        """
        return fundamental_data_utils.get_stock_financials_block_trade(stock_code)

    @staticmethod
    @tool
    def get_stock_financials_forecast(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data of forecast for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data of forecast for the stock.
        """
        return fundamental_data_utils.get_stock_financials_forecast(stock_code)

    @staticmethod
    @tool
    def get_stock_financials(stock_code: Annotated[str, "股票代码，格式如 '000001.SZ'"]):
        """
        Retrieve financial data for a stock.
        Args:
            stock_code (str): Stock code in the format '000001.SZ'
        Returns:
            str: A formatted string containing the financial data for the stock.
        """

        return fundamental_data_utils.get_stock_financials(stock_code)

    @staticmethod
    @tool
    def get_guba_hot_all_data(stock_code: Annotated[str, "股票代码，格式如 '000001'"]):
        """
        Retrieve guba hot topic data for a stock.
        Args:
            stock_code (str): Stock code in the format '000001'
        Returns:
            str: A formatted string containing the guba hot topic data for the stock.
        """
        return social_data_utils.get_guba_hot_all_data(str(stock_code)[:6])

    @staticmethod
    @tool
    def get_guba_all_new_topic_data(stock_code: Annotated[str, "股票代码，格式如 '000001'"]):
        """
        Retrieve guba new topic data for a stock.
        Args:
            stock_code (str): Stock code in the format '000001'
        Returns:
            str: A formatted string containing the guba new topic data for the stock.
        """
        return social_data_utils.get_guba_all_new_topic_data(str(stock_code)[:6])

    @staticmethod
    @tool
    def get_guba_all_new_comment_data(stock_code: Annotated[str, "股票代码，格式如 '000001'"]):
        """
        Retrieve guba new comment data for a stock.
        Args:
            stock_code (str): Stock code in the format '000001'
        Returns:
            str: A formatted string containing the guba new comment data for the stock.
        """
        return social_data_utils.get_guba_all_new_comment_data(str(stock_code)[:6])

    @staticmethod
    @tool
    def get_stock_news_em(
            stock_code: Annotated[str, "股票代码，格式如 '000001'"],
    ):
        """
        指定 stock_code 当日最近 100 条新闻资讯数据
        """
        stock_news_em = news_data_utils.get_stock_news_em(str(stock_code)[:6])
        return stock_news_em

    @staticmethod
    @tool
    def get_index_global():
        """国际主要指数近30日数据"""
        return marco_env_data_utils.get_index_global()

    @staticmethod
    @tool
    def get_china_index_daily():
        """A股指数近30日数据"""
        return marco_env_data_utils.get_china_index_daily()

    @staticmethod
    @tool
    def get_us_tycr():
        """近30日美国每日国债收益率曲线利率"""
        return marco_env_data_utils.get_us_tycr()

    @staticmethod
    @tool
    def get_cn_shibor():
        """近30日上海银行间同业拆放利率"""
        return marco_env_data_utils.get_cn_shibor()

    @staticmethod
    @tool
    def get_cn_m():
        """近1年月度货币供应量"""
        return marco_env_data_utils.get_cn_m()

    @staticmethod
    @tool
    def get_sf_m():
        """近1年月度社会融资数据"""
        return marco_env_data_utils.get_sf_m()

    @staticmethod
    @tool
    def get_cpi_m():
        """近1年月度CPI居民消费价格数据"""
        return marco_env_data_utils.get_cpi_m()

    @staticmethod
    @tool
    def get_ppi_m():
        """近1年月度PPI工业生产者出厂价格指数数据"""
        return marco_env_data_utils.get_ppi_m()

    @staticmethod
    @tool
    def get_gdp_q():
        """近3年季度GDP数据"""
        return marco_env_data_utils.get_gdp_q()

    @staticmethod
    @tool
    def get_pmi_m():
        """近1年月度采购经理人指数数据"""
        return marco_env_data_utils.get_pmi_m()

    @staticmethod
    @tool
    def get_shibor_lpr():
        """近30日LPR贷款基础利率"""
        return marco_env_data_utils.get_shibor_lpr()