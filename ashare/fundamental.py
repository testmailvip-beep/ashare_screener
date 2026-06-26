"""第2层:公司基本面 + 订单量。你最关心的维度,权重最高。
口诀:收入要真(现金流匹配)、利润要净(扣非)、订单要满(合同负债增)、应收要稳。"""
from __future__ import annotations

import config
from ashare import datasource as ds
from ashare.utils import to_float

F = config.FUND


# ───────────────────────── 取数助手 ─────────────────────────
def _latest_row(df):
    """财报宽表按报告期倒序取最新一行 -> dict。"""
    if df is None or df.empty:
        return {}
    d = df.copy()
    if "REPORT_DATE" in d.columns:
        d = d.sort_values("REPORT_DATE", ascending=False)
    return d.iloc[0].to_dict()


def _g(row: dict, *cands):
    """从行里按候选列名取第一个有值的。"""
    for c in cands:
        if c in row:
            v = to_float(row[c])
            if v is not None:
                return v
    return None


def _by_date(df, *cands):
    """把报表宽表整理成 {报告期'YYYY-MM-DD': 值} 字典(取候选列第一个有值的)。"""
    out = {}
    if df is None or df.empty or "REPORT_DATE" not in df.columns:
        return out
    for r in df.to_dict("records"):
        d = str(r.get("REPORT_DATE", ""))[:10]
        for c in cands:
            v = to_float(r.get(c))
            if v is not None:
                out[d] = v
                break
    return out


def _ttm(series: dict):
    """由报告期累计值算 TTM:最新累计 + 去年年报 − 去年同期累计。
    series: {'YYYY-MM-DD': 累计值}。最新期是年报则直接返回。返回 (ttm, 最新期)。"""
    if not series:
        return None, None
    latest = max(series)             # 'YYYY-MM-DD'
    lv = series[latest]
    y, mmdd = latest[:4], latest[5:]
    if mmdd == "12-31":              # 年报,累计即全年
        return lv, latest
    py = str(int(y) - 1)
    annual = series.get(f"{py}-12-31")
    same = series.get(f"{py}-{mmdd}")
    if annual is None or same is None:
        return None, latest
    return lv + annual - same, latest


def _roe_ttm(pf_df, bs_df):
    """TTM ROE(%) = TTM 归母净利 / 平均归母净资产 ×100。口径与年度阈值一致。"""
    profit = _by_date(pf_df, "PARENT_NETPROFIT", "NETPROFIT")
    ttm_profit, latest = _ttm(profit)
    if ttm_profit is None:
        return None
    eq = _by_date(bs_df, "TOTAL_PARENT_EQUITY", "TOTAL_EQUITY")
    if not eq or latest is None:
        return None
    eq_now = eq.get(latest)
    py_same = f"{int(latest[:4]) - 1}{latest[4:]}"
    eq_prev = eq.get(py_same)
    if eq_now is None:
        return None
    avg_eq = (eq_now + eq_prev) / 2 if eq_prev is not None else eq_now
    if avg_eq <= 0:
        return None
    return ttm_profit / avg_eq * 100


def _fa_value(df, *keywords):
    """财务摘要长表:'指标' 列含关键词的行,取最新日期列的值。"""
    if df is None or df.empty or "指标" not in df.columns:
        return None
    date_cols = [c for c in df.columns if str(c).isdigit() and len(str(c)) == 8]
    if not date_cols:
        return None
    latest = max(date_cols)
    for _, r in df.iterrows():
        name = str(r.get("指标", ""))
        if any(k in name for k in keywords):
            v = to_float(r.get(latest))
            if v is not None:
                return v
    return None


def _fa_value_annual(df, *keywords):
    """财务摘要长表:取最近一个**年报(YYYY1231)**列的值,保证口径=年度。"""
    if df is None or df.empty or "指标" not in df.columns:
        return None
    annual_cols = [c for c in df.columns
                   if str(c).isdigit() and len(str(c)) == 8 and str(c).endswith("1231")]
    if not annual_cols:
        return None
    latest = max(annual_cols)
    for _, r in df.iterrows():
        name = str(r.get("指标", ""))
        if any(k in name for k in keywords):
            v = to_float(r.get(latest))
            if v is not None:
                return v
    return None


def _lin(value, ok, good, reverse=False):
    """线性打分 0~100:value 在 [ok, good] 之间线性映射 40~100,越界封顶。
    reverse=True 表示越小越好(如负债率)。"""
    if value is None:
        return None
    if reverse:
        ok, good = -ok, -good
        value = -value
    if value >= good:
        return 100.0
    if value <= ok:
        # ok 处给 40 分,低于 ok 继续线性下探到 0
        span = abs(good - ok) or 1
        return max(0.0, 40 + (value - ok) / span * 60) if value >= ok else max(0.0, 40 - (ok - value) / span * 40)
    span = (good - ok) or 1
    return 40 + (value - ok) / span * 60


def evaluate(code: str):
    bs_df = ds.balance_sheet(code)
    pf_df = ds.profit_sheet(code)
    bs = _latest_row(bs_df)
    pf = _latest_row(pf_df)
    cf = _latest_row(ds.cashflow_sheet(code))
    fa = ds.financial_abstract(code)

    raw = {}        # 原始指标
    subs = {}       # 子项得分 0~100
    notes = []      # 说明 / 预警

    # ── 营收增速 ──
    rev = _g(pf, "TOTAL_OPERATE_INCOME", "OPERATE_INCOME")
    rev_yoy = _g(pf, "TOTAL_OPERATE_INCOME_YOY", "OPERATE_INCOME_YOY")
    raw["营收"] = rev
    raw["营收同比%"] = rev_yoy
    subs["营收增速"] = _lin(rev_yoy, F["rev_growth_ok"], F["rev_growth_good"])

    # ── 扣非净利增速 ──
    dnp_yoy = _g(pf, "DEDUCT_PARENT_NETPROFIT_YOY")
    np_yoy = _g(pf, "PARENT_NETPROFIT_YOY")
    growth = dnp_yoy if dnp_yoy is not None else np_yoy
    raw["扣非净利同比%"] = dnp_yoy
    raw["归母净利同比%"] = np_yoy
    subs["利润增速"] = _lin(growth, 0.0, F["profit_growth_good"])

    # ── 现金流含金量:经营现金流 / 归母净利润 ──
    cfo = _g(cf, "NETCASH_OPERATE")
    npft = _g(pf, "PARENT_NETPROFIT", "NETPROFIT")
    raw["经营现金流净额"] = cfo
    raw["归母净利润"] = npft
    if cfo is not None and npft and npft > 0:
        ratio = cfo / npft
        raw["现金流/净利"] = round(ratio, 2)
        subs["现金流含金量"] = _lin(ratio, F["cfo_to_profit_ok"], F["cfo_to_profit_good"])
        if ratio < F["cfo_to_profit_ok"]:
            notes.append(f"⚠ 现金流/净利仅{ratio:.2f},利润含金量低")
    elif npft is not None and npft <= 0:
        subs["现金流含金量"] = 20.0
        notes.append("⚠ 归母净利为负")

    # ── 应收 vs 营收(应收暴增预警)──
    ar_yoy = _g(bs, "ACCOUNTS_RECE_YOY")
    raw["应收同比%"] = ar_yoy
    if ar_yoy is not None and rev_yoy is not None and rev_yoy > 0:
        r = ar_yoy / rev_yoy
        raw["应收增速/营收增速"] = round(r, 2)
        if ar_yoy > 0 and r > F["ar_vs_rev_warn"]:
            subs["应收质量"] = 25.0
            notes.append(f"⚠ 应收增速({ar_yoy:.0f}%)远超营收({rev_yoy:.0f}%),警惕赊销/虚增")
        else:
            subs["应收质量"] = 80.0

    # ── 合同负债(订单量代理)──
    cl = _g(bs, "CONTRACT_LIAB")
    cl_yoy = _g(bs, "CONTRACT_LIAB_YOY")
    raw["合同负债"] = cl
    raw["合同负债同比%"] = cl_yoy
    if cl and rev and cl / rev > 0.02:   # 合同负债有意义(占营收>2%)才计分
        subs["订单(合同负债)"] = _lin(cl_yoy, 0.0, F["contract_liab_growth_good"])
        if cl_yoy is not None and cl_yoy > F["contract_liab_growth_good"]:
            notes.append(f"✓ 合同负债同比+{cl_yoy:.0f}%,在手订单饱满")
    else:
        notes.append("· 合同负债占比低/缺失,订单项不适用(可查公告/调研补充)")

    # ── 毛利率 / ROE / 资产负债率 ──
    # 毛利率、资产负债率是比率,单季≈年度,口径中性,直接取摘要最新值。
    gm = _fa_value(fa, "毛利率")
    debt = _fa_value(fa, "资产负债率")
    # ROE 是与期间长度相关的指标:单季 ROE ≈ 年度/4,直接拿单季比年度阈值会系统性低估。
    # 故优先自算 TTM ROE;失败则回退年报列;再不行才用单季值并标注。
    roe = _roe_ttm(pf_df, bs_df)
    roe_basis = "TTM"
    if roe is None:
        roe = _fa_value_annual(fa, "净资产收益率", "ROE")
        roe_basis = "年报"
    if roe is None:
        roe = _fa_value(fa, "净资产收益率", "ROE")
        roe_basis = "单季(口径偏低,仅参考)"
    raw["毛利率%"] = gm
    raw["ROE%"] = round(roe, 2) if roe is not None else None
    raw["ROE口径"] = roe_basis if roe is not None else None
    raw["资产负债率%"] = debt
    if gm is not None:
        subs["毛利率"] = _lin(gm, F["gross_margin_floor"], F["gross_margin_floor"] + 25)
    if roe is not None:
        subs["ROE"] = _lin(roe, F["roe_ok"], F["roe_good"])
        if roe_basis.startswith("单季"):
            notes.append("⚠ ROE 仅取到单季值,实际偏低,得分仅供参考")
    if debt is not None:
        # 负债率越低越好;70% 以上明显扣分(非金融)
        subs["负债率"] = 100.0 if debt < 40 else (60.0 if debt < F["debt_ratio_high"] else 25.0)

    valid = {k: v for k, v in subs.items() if v is not None}
    score = sum(valid.values()) / len(valid) if valid else None

    return {
        "score": round(score, 1) if score is not None else None,
        "subs": {k: round(v, 0) for k, v in valid.items()},
        "raw": raw,
        "notes": notes,
        "missing": score is None,
    }
