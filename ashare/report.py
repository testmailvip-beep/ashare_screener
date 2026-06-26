"""把评估结果渲染成可读的文本报告。"""
from __future__ import annotations
import config

_DECISION_LABEL = {
    "BUY": "✅ 可建仓", "WATCH": "👀 观察", "PASS": "❌ 放弃",
    "VETO": "⛔ 一票否决", "NO_DATA": "❓ 数据不足",
}
_GATE_LABEL = {"OPEN": "全开(可做多)", "HALF": "半开(降仓)",
               "CLOSED": "关闭(建议空仓)", "UNKNOWN": "未知(指数数据不足)"}


def _kv(d: dict) -> str:
    return "  ".join(f"{k}={v}" for k, v in d.items() if v is not None)


def render(r: dict) -> str:
    L = []
    head = f"{r['code']} {r.get('name') or ''}".strip()
    L.append("═" * 60)
    L.append(f" {head}   总分 {r['total']}/100   {_DECISION_LABEL[r['decision']]}")
    L.append(f" 建议:{r['action']}")
    L.append("═" * 60)

    # 一票否决
    v = r["veto"]
    if v["reasons"]:
        L.append("⛔ 否决理由:")
        for x in v["reasons"]:
            L.append(f"    • {x}")
    if v["warnings"]:
        L.append("⚠ 风险提示:")
        for x in v["warnings"]:
            L.append(f"    • {x}")
    if v.get("unchecked"):
        L.append("❓ 以下风控项未能核查(数据源失败,勿当作\"无风险\"):")
        for x in v["unchecked"]:
            L.append(f"    • {x}")
    if v["checks"]:
        L.append("   风控核查:" + _kv(v["checks"]))

    # 大盘闸门
    mkt = r["layers"]["market"]
    L.append("")
    L.append(f"〔第0层 市场环境〕 {mkt['score']}分  闸门:{_GATE_LABEL.get(r['gate'])}"
             + (f"  (偏多{mkt['bull']}/{mkt['total']})" if not mkt['missing'] else "  (数据缺失)"))
    if mkt.get("signals"):
        L.append("   " + _kv(mkt["signals"]))
    if r["capped"]:
        cap = config.MARKET_HALF_CAP if r["gate"] == "HALF" else config.MARKET_CLOSED_CAP
        L.append(f"   ⚠ 大盘{_GATE_LABEL.get(r['gate'])},总分已封顶至 {cap}")

    # 各层
    order = [("industry", "第1层 行业/政策"), ("fundamental", "第2层 基本面+订单"),
             ("valuation", "第3层 估值"), ("timing", "第4层 择时")]
    for key, title in order:
        ly = r["layers"][key]
        w = config.WEIGHTS[key]
        sc = ly.get("score")
        L.append("")
        L.append(f"〔{title}〕 {sc if sc is not None else '—'}分 (权重{w})"
                 + (f"  贡献{r['contrib'].get(key)}分" if key in r["contrib"] else "  [缺数据,不计权]"))
        if ly.get("subs"):
            L.append("   子项:" + "  ".join(f"{k}:{int(v)}" for k, v in ly["subs"].items()))
        if ly.get("raw"):
            shown = {k: val for k, val in ly["raw"].items() if val is not None}
            if shown:
                L.append("   指标:" + _kv(shown))
        for n in ly.get("notes", []):
            L.append(f"   {n}")

    L.append("")
    L.append("─" * 60)
    L.append("说明:本报告为量化决策框架输出,非投资建议。建仓前请自行复核"
             "公告/调研纪要,并设置止损。数据源 akshare,部分接口受网络环境影响可能缺失。")
    return "\n".join(L)
