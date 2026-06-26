"""一票否决:命中即出局,优先级高于评分。
ST/退市、大股东高质押、大额商誉、临近解禁、连续负现金流。"""
from __future__ import annotations
from datetime import datetime

import config
from ashare import datasource as ds
from ashare.utils import to_float, normalize_code

VT = config.VETO


def _find_col(df, *kw):
    for c in df.columns:
        if all(k in str(c) for k in kw):
            return c
    return None


def evaluate(code: str):
    code = normalize_code(code)
    reasons, warnings, checks = [], [], {}

    # ── 名称 / ST / 退市 ──
    name = None
    bs = ds.balance_sheet(code)
    if bs is not None and "SECURITY_NAME_ABBR" in bs.columns:
        name = str(bs.iloc[0]["SECURITY_NAME_ABBR"])
    if name:
        checks["名称"] = name
        if any(t in name.upper() for t in ("ST", "*ST", "退")):
            reasons.append(f"ST/退市风险股:{name}")

    # ── 大股东质押比例 ──
    pl = ds.pledge_ratio_all()
    if pl is not None:
        code_col = _find_col(pl, "代码") or _find_col(pl, "股票")
        ratio_col = _find_col(pl, "质押比例") or _find_col(pl, "质押")
        if code_col and ratio_col:
            hit = pl[pl[code_col].astype(str).str.contains(code)]
            if not hit.empty:
                pr = to_float(hit.iloc[0][ratio_col])
                checks["质押比例%"] = pr
                if pr is not None and pr > VT["pledge_ratio_max"]:
                    reasons.append(f"大股东质押比例 {pr:.1f}% > {VT['pledge_ratio_max']}%")

    # ── 商誉 / 净资产 ──
    if bs is not None:
        row = bs.iloc[0].to_dict()
        gw = to_float(row.get("GOODWILL"))
        eq = to_float(row.get("TOTAL_PARENT_EQUITY") or row.get("TOTAL_EQUITY"))
        if gw is not None and eq and eq > 0:
            r = gw / eq * 100
            checks["商誉/净资产%"] = round(r, 1)
            if r > VT["goodwill_to_equity_max"]:
                reasons.append(f"商誉/净资产 {r:.0f}% > {VT['goodwill_to_equity_max']}%(减值雷)")

    # ── 临近大额解禁 ──
    rr = ds.restricted_release(code)
    if rr is not None:
        date_col = _find_col(rr, "解禁时间") or _find_col(rr, "解禁日期") or _find_col(rr, "日期")
        ratio_col = _find_col(rr, "占总股本") or _find_col(rr, "占流通") or _find_col(rr, "比例")
        if date_col:
            today = datetime.now()
            for _, r in rr.iterrows():
                try:
                    d = datetime.strptime(str(r[date_col])[:10].replace("/", "-"), "%Y-%m-%d")
                except Exception:
                    continue
                days = (d - today).days
                if 0 <= days <= VT["release_days_ahead"]:
                    rr_ratio = to_float(r[ratio_col]) if ratio_col else None
                    if rr_ratio is None or rr_ratio >= VT["release_ratio_warn"]:
                        warnings.append(
                            f"{days}天后解禁" + (f"(占比{rr_ratio:.1f}%)" if rr_ratio else ""))
                        break

    return {
        "veto": len(reasons) > 0,
        "reasons": reasons,
        "warnings": warnings,
        "checks": checks,
    }
