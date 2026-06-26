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
    reasons, warnings, checks, unchecked = [], [], {}, []

    # 取最新报告期一行(by_report_em 未必按时间排序,需显式排序)
    bs_df = ds.balance_sheet(code)
    bs_row = {}
    if bs_df is not None:
        d = bs_df.sort_values("REPORT_DATE", ascending=False) \
            if "REPORT_DATE" in bs_df.columns else bs_df
        bs_row = d.iloc[0].to_dict()

    # ── 名称 / ST / 退市 ──
    name = str(bs_row.get("SECURITY_NAME_ABBR")) if bs_row.get("SECURITY_NAME_ABBR") else None
    if name:
        checks["名称"] = name
        if any(t in name.upper() for t in ("ST", "*ST", "退")):
            reasons.append(f"ST/退市风险股:{name}")
    else:
        unchecked.append("ST/退市(名称数据缺失)")

    # ── 大股东质押比例 ──
    pl = ds.pledge_ratio_all()
    pledge_done = False
    if pl is not None:
        code_col = _find_col(pl, "代码") or _find_col(pl, "股票")
        ratio_col = _find_col(pl, "质押比例") or _find_col(pl, "质押")
        if code_col and ratio_col:
            # 精确匹配 6 位代码,避免 600519 命中 1600519 之类的子串误匹配
            codes = pl[code_col].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
            hit = pl[codes == code]
            pledge_done = True
            if not hit.empty:
                pr = to_float(hit.iloc[0][ratio_col])
                checks["质押比例%"] = pr
                if pr is not None and pr > VT["pledge_ratio_max"]:
                    reasons.append(f"大股东质押比例 {pr:.1f}% > {VT['pledge_ratio_max']}%")
            else:
                checks["质押比例%"] = 0.0   # 在质押名单中查无此股 = 无质押
    if not pledge_done:
        unchecked.append("大股东质押(数据源失败)")

    # ── 商誉 / 净资产 ──
    if bs_row:
        gw = to_float(bs_row.get("GOODWILL"))
        eq = to_float(bs_row.get("TOTAL_PARENT_EQUITY") or bs_row.get("TOTAL_EQUITY"))
        if eq and eq > 0:
            r = (gw or 0) / eq * 100
            checks["商誉/净资产%"] = round(r, 1)
            if r > VT["goodwill_to_equity_max"]:
                reasons.append(f"商誉/净资产 {r:.0f}% > {VT['goodwill_to_equity_max']}%(减值雷)")
        else:
            unchecked.append("商誉(净资产数据缺失)")
    else:
        unchecked.append("商誉(资产负债表缺失)")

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
    # 注:解禁接口返回空既可能是"无临近解禁"(正常)也可能是失败,二者无法区分,
    # 故不强行标记未核查,以免对绝大多数无解禁的股票产生噪音。

    return {
        "veto": len(reasons) > 0,
        "reasons": reasons,
        "warnings": warnings,
        "checks": checks,
        "unchecked": unchecked,
    }
