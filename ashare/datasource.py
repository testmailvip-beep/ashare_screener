"""数据源层:封装 akshare。每个函数独立容错——拿不到就返回 None 并记日志,
绝不让单个接口故障拖垮整个评估。所有结果带磁盘缓存。"""
from __future__ import annotations
import time
from datetime import datetime, timedelta

import pandas as pd

try:
    import akshare as ak
except Exception as e:  # pragma: no cover
    ak = None
    _AK_ERR = e

from ashare.utils import log, disk_cache, to_em_symbol, normalize_code


def _safe(fn, what: str, retries: int = 3):
    """执行 akshare 调用,异常转为 None + 日志。对网络类失败重试若干次
    (公司代理偶发 ProxyError/连接重置,重试能显著降低误判为'数据缺失')。"""
    if ak is None:
        log(f"  ✗ akshare 未安装: {_AK_ERR}")
        return None
    for attempt in range(retries):
        try:
            df = fn()
            if df is None or (hasattr(df, "empty") and df.empty):
                log(f"  ∅ {what}: 返回空")
                return None
            return df
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
                continue
            log(f"  ✗ {what}: {type(e).__name__}: {str(e)[:120]}")
            return None


def _today() -> str:
    return datetime.now().strftime("%Y%m%d")


def _days_ago(n: int) -> str:
    return (datetime.now() - timedelta(days=n)).strftime("%Y%m%d")


# ───────────────────────── 行情 ─────────────────────────
@disk_cache(ttl=60 * 30)
def index_hist(symbol: str, days: int = 400):
    df = _safe(
        lambda: ak.index_zh_a_hist(
            symbol=symbol, period="daily",
            start_date=_days_ago(days), end_date=_today()),
        f"index_hist {symbol}(em)")
    if df is not None:
        return df
    # 回退新浪(push2 被拦时):列名英文,统一成中文并截取近段
    prefix = "sh" if symbol.startswith(("0", "9")) else "sz"
    sina = _safe(lambda: ak.stock_zh_index_daily(symbol=prefix + symbol),
                 f"index_hist {symbol}(sina)")
    if sina is not None:
        sina = sina.rename(columns={"date": "日期", "close": "收盘",
                                    "volume": "成交量", "open": "开盘",
                                    "high": "最高", "low": "最低"})
        return sina.tail(days).reset_index(drop=True)
    return None


@disk_cache(ttl=60 * 30)
def stock_hist(code: str, days: int = 400, adjust: str = "qfq"):
    c = normalize_code(code)
    return _safe(
        lambda: ak.stock_zh_a_hist(
            symbol=c, period="daily",
            start_date=_days_ago(days), end_date=_today(), adjust=adjust),
        f"stock_hist {c}")


@disk_cache(ttl=60 * 60 * 24)
def all_a_codes():
    """全 A 股代码+名称清单(不依赖被拦的 push2)。"""
    return _safe(lambda: ak.stock_info_a_code_name(), "all_a_codes")


@disk_cache(ttl=60 * 60 * 6)
def stock_hist_full(code: str, start: str = "20160101", adjust: str = "qfq"):
    """长历史日线(回测用)。"""
    c = normalize_code(code)
    return _safe(
        lambda: ak.stock_zh_a_hist(
            symbol=c, period="daily",
            start_date=start, end_date=_today(), adjust=adjust),
        f"stock_hist_full {c}")


@disk_cache(ttl=60 * 60)
def board_industry_hist(board_name: str, days: int = 120):
    return _safe(
        lambda: ak.stock_board_industry_hist_em(
            symbol=board_name, start_date=_days_ago(days),
            end_date=_today(), period="日k", adjust=""),
        f"board_industry_hist {board_name}")


@disk_cache(ttl=60 * 30)
def spot_all():
    """全市场实时快照(含 PE/PB/市值/名称)。push2 接口常被代理拦,失败回退新浪。"""
    df = _safe(lambda: ak.stock_zh_a_spot_em(), "spot_all(em)")
    if df is not None:
        return df
    return _safe(lambda: ak.stock_zh_a_spot(), "spot_all(sina)")


@disk_cache(ttl=60 * 60 * 12)
def valuation_hist(code: str):
    """个股 PE/PB/PEG 历史(用于估值分位)。东财 datacenter 接口,不依赖被拦的 push2。"""
    c = normalize_code(code)
    return _safe(lambda: ak.stock_value_em(symbol=c),
                 f"valuation_hist {c}")


@disk_cache(ttl=60 * 60 * 24)
def individual_info(code: str):
    c = normalize_code(code)
    return _safe(lambda: ak.stock_individual_info_em(symbol=c),
                 f"individual_info {c}")


# ───────────────────────── 财报三表 ─────────────────────────
@disk_cache()
def balance_sheet(code: str):
    sym = to_em_symbol(code)
    return _safe(lambda: ak.stock_balance_sheet_by_report_em(symbol=sym),
                 f"balance_sheet {sym}")


@disk_cache()
def profit_sheet(code: str):
    sym = to_em_symbol(code)
    return _safe(lambda: ak.stock_profit_sheet_by_report_em(symbol=sym),
                 f"profit_sheet {sym}")


@disk_cache()
def cashflow_sheet(code: str):
    sym = to_em_symbol(code)
    return _safe(lambda: ak.stock_cash_flow_sheet_by_report_em(symbol=sym),
                 f"cashflow_sheet {sym}")


@disk_cache()
def financial_abstract(code: str):
    """财务摘要(长表:'指标' 行 x 日期列),含 ROE/毛利率/负债率等比率。"""
    c = normalize_code(code)
    return _safe(lambda: ak.stock_financial_abstract(symbol=c),
                 f"financial_abstract {c}")


# ───────────────────────── 资金面 ─────────────────────────
@disk_cache(ttl=60 * 60)
def northbound_summary():
    return _safe(lambda: ak.stock_hsgt_fund_flow_summary_em(),
                 "northbound_summary")


@disk_cache(ttl=60 * 60)
def northbound_individual(code: str):
    c = normalize_code(code)
    return _safe(lambda: ak.stock_hsgt_individual_em(symbol=c),
                 f"northbound_individual {c}")


# ───────────────────────── 风控数据 ─────────────────────────
@disk_cache(ttl=60 * 60 * 24)
def pledge_ratio_all():
    """全市场质押比例(按最近交易日)。逐日回退找最近一期。"""
    for back in range(0, 30, 5):
        d = (datetime.now() - timedelta(days=back)).strftime("%Y%m%d")
        df = _safe(lambda: ak.stock_gpzy_pledge_ratio_em(date=d),
                   f"pledge_ratio {d}")
        if df is not None:
            return df
    return None


@disk_cache(ttl=60 * 60 * 24)
def restricted_release(code: str):
    c = normalize_code(code)
    return _safe(lambda: ak.stock_restricted_release_queue_em(symbol=c),
                 f"restricted_release {c}")
