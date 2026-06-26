"""第0层:市场环境闸门。判断"现在能不能买"。
基准沪深300:趋势/动量/量能/北向。偏多信号越多,闸门越开。"""
from __future__ import annotations

import config
from ashare import datasource as ds
from ashare.utils import to_float, clamp


def _ma(values, n):
    if len(values) < n:
        return None
    return sum(values[-n:]) / n


def evaluate():
    signals = {}        # 名称 -> True/False/None
    detail = {}
    df = ds.index_hist(config.INDEX_SYMBOL, days=400)

    if df is not None and "收盘" in df.columns:
        close = [to_float(x) for x in df["收盘"].tolist() if to_float(x) is not None]
        vol = [to_float(x) for x in df.get("成交量", []).tolist()] if "成交量" in df.columns else []
        last = close[-1]
        ma20, ma60 = _ma(close, 20), _ma(close, 60)
        ma60_prev = _ma(close[:-10], 60) if len(close) > 70 else None

        # 1 收盘 > MA60(中期趋势在多头)
        signals["站上MA60"] = (ma60 is not None and last > ma60)
        # 2 MA60 向上(趋势方向)
        signals["MA60向上"] = (ma60 is not None and ma60_prev is not None and ma60 > ma60_prev)
        # 3 收盘 > MA20(短期强势)
        signals["站上MA20"] = (ma20 is not None and last > ma20)
        # 4 20日动量为正
        if len(close) > 21:
            signals["20日动量>0"] = (last / close[-21] - 1) > 0
        # 5 量能放大(近5日均量 > 20日均量)
        v5, v20 = _ma(vol, 5), _ma(vol, 20)
        if v5 and v20:
            signals["量能放大"] = v5 > v20

        detail["最新点位"] = round(last, 1)
        detail["MA20/MA60"] = (round(ma20, 1) if ma20 else None,
                               round(ma60, 1) if ma60 else None)
    else:
        detail["指数数据"] = "缺失(指数接口不可用)"

    # 6 北向资金近期净流入
    nb = ds.northbound_summary()
    nb_net = None
    if nb is not None:
        for col in nb.columns:
            if "净买" in col or ("净" in col and "流入" in col):
                nums = [to_float(x) for x in nb[col].tolist()]
                nums = [x for x in nums if x is not None]
                if nums:
                    nb_net = sum(nums)
                    break
    if nb_net is not None:
        signals["北向净流入"] = nb_net > 0
        detail["北向合计(估)"] = round(nb_net, 1)

    decided = {k: v for k, v in signals.items() if v is not None}
    bull = sum(1 for v in decided.values() if v)
    total = len(decided)
    score = clamp(bull / total * 100) if total else 50.0  # 无数据给中性

    if bull >= config.MARKET_GATE_OPEN:
        gate = "OPEN"      # 全开
    elif total < config.MARKET_GATE_OPEN:
        gate = "UNKNOWN"   # 信号不足(数据缺失),不做闸门约束
    elif bull == config.MARKET_GATE_HALF:
        gate = "HALF"      # 半开:降仓,只做最强方向
    else:
        gate = "CLOSED"    # 关闭:建议空仓

    return {
        "score": round(score, 1),
        "gate": gate,
        "bull": bull,
        "total": total,
        "signals": {k: ("多" if v else "空") for k, v in decided.items()},
        "detail": detail,
        "missing": total == 0,
    }
