"""第3层:估值。优先用 PE/PB 历史分位(越低越便宜),辅以 PEG。
数据用乐咕乐股每日指标,不依赖被拦截的实时快照接口。"""
from __future__ import annotations

import config
from ashare import datasource as ds
from ashare.utils import to_float, pct_rank

V = config.VAL


def _series(df, *cands):
    for c in cands:
        if c in df.columns:
            return [to_float(x) for x in df[c].tolist()]
    return None


def evaluate(code: str, profit_growth: float | None = None):
    df = ds.valuation_hist(code)
    raw, subs, notes = {}, {}, []

    if df is not None and not df.empty:
        # 按时间排序,取近 N 年
        tcol = "数据日期" if "数据日期" in df.columns else df.columns[0]
        df = df.sort_values(tcol)
        n = min(len(df), V["pe_lookback_days"])
        sub = df.tail(n)

        pe = _series(sub, "PE(TTM)", "pe", "pe_ttm", "PE(静)")
        pb = _series(sub, "市净率", "pb")
        if pe:
            cur_pe = next((x for x in reversed(pe) if x is not None), None)
            raw["PE(动)"] = round(cur_pe, 1) if cur_pe else None
            if cur_pe and cur_pe > 0:
                p = pct_rank([x for x in pe if x and x > 0], cur_pe)
                raw["PE历史分位"] = round(p, 2) if p is not None else None
                if p is not None:
                    subs["PE分位"] = 100.0 if p <= V["pe_pctl_cheap"] else (
                        65.0 if p <= V["pe_pctl_fair"] else 30.0)
                # PEG
                if profit_growth and profit_growth > 0:
                    peg = cur_pe / profit_growth
                    raw["PEG"] = round(peg, 2)
                    subs["PEG"] = 100.0 if peg < V["peg_cheap"] else (
                        60.0 if peg < 2 else 30.0)
            elif cur_pe and cur_pe <= 0:
                subs["PE分位"] = 25.0
                notes.append("⚠ PE为负(亏损),估值法不适用")
        if pb:
            cur_pb = next((x for x in reversed(pb) if x is not None), None)
            raw["PB"] = round(cur_pb, 2) if cur_pb else None
            if cur_pb and cur_pb > 0:
                p = pct_rank([x for x in pb if x and x > 0], cur_pb)
                raw["PB历史分位"] = round(p, 2) if p is not None else None
                if p is not None:
                    subs["PB分位"] = 100.0 if p <= V["pb_pctl_cheap"] else (
                        65.0 if p <= 0.6 else 30.0)
    else:
        notes.append("· 估值历史数据缺失")

    valid = {k: v for k, v in subs.items() if v is not None}
    score = sum(valid.values()) / len(valid) if valid else None
    return {
        "score": round(score, 1) if score is not None else None,
        "subs": valid,
        "raw": raw,
        "notes": notes,
        "missing": score is None,
    }
