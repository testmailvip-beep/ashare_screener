"""聚合打分:五层加权 -> 0~100;叠加一票否决与闸门约束;给出操作建议。"""
from __future__ import annotations

import config
from ashare import market, industry, fundamental, valuation, timing, filters
from ashare.utils import to_float, log

W = config.WEIGHTS


def evaluate_stock(code: str, policy_adjust: float = 0.0, market_ctx: dict | None = None):
    """对单只股票完整评估。market_ctx 可复用批量场景下算好的市场环境。"""
    log(f"▶ 评估 {code} ...")
    mkt = market_ctx or market.evaluate()
    veto = filters.evaluate(code)
    fund = fundamental.evaluate(code)

    # 估值需要利润增速算 PEG
    pg = fund["raw"].get("扣非净利同比%") or fund["raw"].get("归母净利同比%")
    val = valuation.evaluate(code, profit_growth=pg)
    ind = industry.evaluate(code, policy_adjust=policy_adjust)
    tim = timing.evaluate(code)

    layers = {
        "market": mkt, "industry": ind, "fundamental": fund,
        "valuation": val, "timing": tim,
    }

    # 加权:缺失维度不计权,其余按原比例归一,避免"缺数据=0分"的误杀
    num = den = 0.0
    contrib = {}
    for key, w in W.items():
        s = layers[key].get("score")
        if s is not None:
            num += s * w
            den += w
            contrib[key] = round(s * w / 100, 1)
    total = num / den if den else None     # 0~100

    # 闸门约束:封顶即是约束本身(关闭→55、半开→68,均低于建仓线 75,
    # 故关闭/半开市场结构上不会给出 BUY)。封顶后把闸门原因写进建议。
    gate = mkt.get("gate", "OPEN")
    capped = False
    if total is not None and gate == "CLOSED" and total > config.MARKET_CLOSED_CAP:
        total, capped = config.MARKET_CLOSED_CAP, True
    elif total is not None and gate == "HALF" and total > config.MARKET_HALF_CAP:
        total, capped = config.MARKET_HALF_CAP, True

    # 决策(按总分分档;闸门已通过封顶体现)
    if veto["veto"]:
        decision, action = "VETO", "一票否决,放弃"
    elif total is None:
        decision, action = "NO_DATA", "数据不足,无法评分"
    elif total >= config.BUY_SCORE:
        decision, action = "BUY", "可分批建仓(配合止损)"
    elif total >= config.WATCH_SCORE:
        decision, action = "WATCH", "进观察池,等择时/闸门改善"
    else:
        decision, action = "PASS", "不符合标准,放弃"

    # 闸门补充说明(仅在因闸门被压分时追加,避免误导)
    if capped and gate == "CLOSED":
        action += ";大盘闸门关闭,建议空仓等待"
    elif capped and gate == "HALF":
        action += ";大盘半开,若做也只宜半仓、不追高"

    return {
        "code": code,
        "name": veto["checks"].get("名称"),
        "total": round(total, 1) if total is not None else None,
        "decision": decision,
        "action": action,
        "gate": gate,
        "capped": capped,
        "contrib": contrib,
        "layers": layers,
        "veto": veto,
    }
