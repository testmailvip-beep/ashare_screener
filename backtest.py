#!/usr/bin/env python3
"""时点(point-in-time)回测引擎。

核心:用线上同一套打分逻辑,但每个历史日期只用"当时已公布"的数据——
财报按 NOTICE_DATE(公告日)过滤,价格/估值分位只用截止当天的历史,杜绝前视偏差。
然后统计:分数能否预测未来收益(IC + 分档前向收益 + 超额收益)。

用法:
  python backtest.py                      # 默认一篮子知名股
  python backtest.py 600519 300750 ...    # 指定代码
  python backtest.py --start 2019-01 --horizon 60
"""
from __future__ import annotations
import sys
import argparse

import numpy as np
import pandas as pd

import config
from ashare import datasource as ds
from ashare.fundamental import _lin, _ttm
from ashare.utils import to_float, normalize_code, set_verbose, clamp

F, V, T, W = config.FUND, config.VAL, config.TIMING, config.WEIGHTS

# 默认一篮子:覆盖不同结局(长牛 / 暴涨暴跌 / 周期 / 价值回落)
DEFAULT_UNIVERSE = [
    "600519",  # 贵州茅台
    "300750",  # 宁德时代
    "000858",  # 五粮液
    "002594",  # 比亚迪
    "601318",  # 中国平安
    "600036",  # 招商银行
    "601012",  # 隆基绿能
    "603288",  # 海天味业
]


# ───────────────────────── 数据装载(每股一次) ─────────────────────────
def _to_ts(s):
    return pd.to_datetime(s, errors="coerce")


def load(code: str):
    code = normalize_code(code)
    px = ds.stock_hist_full(code)
    if px is None or "收盘" not in px.columns:
        return None
    px = px.copy()
    px["dt"] = _to_ts(px["日期"])
    px = px.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)

    idx = ds.index_hist(config.INDEX_SYMBOL, days=4000)
    if idx is not None and "收盘" in idx.columns:
        idx = idx.copy()
        idx["dt"] = _to_ts(idx["日期"])
        idx = idx.dropna(subset=["dt"]).sort_values("dt")
        idx_close = pd.Series(idx["收盘"].map(to_float).values, index=idx["dt"].values)
    else:
        idx_close = None

    val = ds.valuation_hist(code)
    if val is not None:
        val = val.copy()
        val["dt"] = _to_ts(val["数据日期"])
        val = val.dropna(subset=["dt"]).sort_values("dt")

    def prep_sheet(df):
        if df is None or df.empty:
            return None
        d = df.copy()
        d["rdt"] = _to_ts(d["REPORT_DATE"])
        d["ndt"] = _to_ts(d.get("NOTICE_DATE"))
        return d.dropna(subset=["rdt"])

    return {
        "code": code, "px": px, "idx": idx_close, "val": val,
        "bs": prep_sheet(ds.balance_sheet(code)),
        "pf": prep_sheet(ds.profit_sheet(code)),
        "cf": prep_sheet(ds.cashflow_sheet(code)),
    }


# ───────────────────────── 各层时点打分 ─────────────────────────
def _ma(a, n):
    return np.mean(a[-n:]) if len(a) >= n else None


def score_market(ctx, asof):
    idx = ctx["idx"]
    if idx is None:
        return None
    s = idx[idx.index <= asof]
    if len(s) < 70:
        return None
    c = [to_float(x) for x in s.values if to_float(x) is not None]
    last = c[-1]
    ma20, ma60 = _ma(c, 20), _ma(c, 60)
    ma60p = _ma(c[:-10], 60)
    sig = []
    sig.append(ma60 and last > ma60)
    sig.append(ma60 and ma60p and ma60 > ma60p)
    sig.append(ma20 and last > ma20)
    sig.append(len(c) > 21 and (last / c[-21] - 1) > 0)
    sig = [bool(x) for x in sig if x is not None]
    bull = sum(sig)
    score = bull / len(sig) * 100 if sig else 50.0
    gate = "OPEN" if bull >= 3 else ("UNKNOWN" if len(sig) < 3 else
                                     ("HALF" if bull == 2 else "CLOSED"))
    return score, gate


def _asof_rows(df, asof):
    """财报:只保留公告日(无公告日则报告期+4月近似)<= asof 的行。"""
    if df is None:
        return None
    ndt = df["ndt"].fillna(df["rdt"] + pd.Timedelta(days=120))
    sub = df[ndt <= asof]
    return sub if not sub.empty else None


def _series_by_report(df, col):
    out = {}
    for _, r in df.iterrows():
        v = to_float(r.get(col))
        if v is not None:
            out[str(r["rdt"].date())] = v
    return out


def score_fundamental(ctx, asof):
    pf = _asof_rows(ctx["pf"], asof)
    bs = _asof_rows(ctx["bs"], asof)
    cf = _asof_rows(ctx["cf"], asof)
    if pf is None:
        return None
    pf_last = pf.sort_values("rdt").iloc[-1]
    bs_last = bs.sort_values("rdt").iloc[-1] if bs is not None else {}
    cf_last = cf.sort_values("rdt").iloc[-1] if cf is not None else {}
    subs = {}

    rev = to_float(pf_last.get("TOTAL_OPERATE_INCOME")) or to_float(pf_last.get("OPERATE_INCOME"))
    rev_yoy = to_float(pf_last.get("TOTAL_OPERATE_INCOME_YOY"))
    subs["营收增速"] = _lin(rev_yoy, F["rev_growth_ok"], F["rev_growth_good"])
    growth = to_float(pf_last.get("DEDUCT_PARENT_NETPROFIT_YOY"))
    if growth is None:
        growth = to_float(pf_last.get("PARENT_NETPROFIT_YOY"))
    subs["利润增速"] = _lin(growth, 0.0, F["profit_growth_good"])

    npft = to_float(pf_last.get("PARENT_NETPROFIT"))
    cfo = to_float(cf_last.get("NETCASH_OPERATE")) if len(cf_last) else None
    if cfo is not None and npft and npft > 0:
        subs["现金流含金量"] = _lin(cfo / npft, F["cfo_to_profit_ok"], F["cfo_to_profit_good"])

    ar_yoy = to_float(bs_last.get("ACCOUNTS_RECE_YOY")) if len(bs_last) else None
    if ar_yoy is not None and rev_yoy and rev_yoy > 0:
        subs["应收质量"] = 25.0 if (ar_yoy > 0 and ar_yoy / rev_yoy > F["ar_vs_rev_warn"]) else 80.0

    cl = to_float(bs_last.get("CONTRACT_LIAB")) if len(bs_last) else None
    cl_yoy = to_float(bs_last.get("CONTRACT_LIAB_YOY")) if len(bs_last) else None
    if cl and rev and cl / rev > 0.02:
        subs["订单"] = _lin(cl_yoy, 0.0, F["contract_liab_growth_good"])

    # 毛利率(单季近似年度,比率口径中性)
    oi = to_float(pf_last.get("OPERATE_INCOME")) or rev
    oc = to_float(pf_last.get("OPERATE_COST"))
    if oi and oc is not None and oi > 0:
        subs["毛利率"] = _lin((oi - oc) / oi * 100, F["gross_margin_floor"], F["gross_margin_floor"] + 25)

    # ROE TTM(时点:用已公告报表算)
    prof_series = _series_by_report(pf, "PARENT_NETPROFIT")
    ttm_profit, latest = _ttm(prof_series)
    if ttm_profit is not None and bs is not None:
        eq_series = _series_by_report(bs, "TOTAL_PARENT_EQUITY") or _series_by_report(bs, "TOTAL_EQUITY")
        eq_now = eq_series.get(latest)
        py_same = f"{int(latest[:4])-1}{latest[4:]}"
        eq_prev = eq_series.get(py_same)
        if eq_now:
            avg_eq = (eq_now + eq_prev) / 2 if eq_prev is not None else eq_now
            if avg_eq > 0:
                subs["ROE"] = _lin(ttm_profit / avg_eq * 100, F["roe_ok"], F["roe_good"])

    # 资产负债率
    if len(bs_last):
        ta = to_float(bs_last.get("TOTAL_ASSETS"))
        tl = to_float(bs_last.get("TOTAL_LIABILITIES"))
        if ta and ta > 0 and tl is not None:
            debt = tl / ta * 100
            subs["负债率"] = 100.0 if debt < 40 else (60.0 if debt < F["debt_ratio_high"] else 25.0)

    valid = {k: v for k, v in subs.items() if v is not None}
    return (sum(valid.values()) / len(valid), growth) if valid else None


def score_valuation(ctx, asof, growth):
    val = ctx["val"]
    if val is None:
        return None
    sub = val[val["dt"] <= asof].tail(V["pe_lookback_days"])
    if len(sub) < 60:
        return None
    subs = {}
    pe = [to_float(x) for x in sub.get("PE(TTM)", pd.Series()).tolist()]
    pe = [x for x in pe if x is not None]
    if pe:
        cur = pe[-1]
        pos = [x for x in pe if x > 0]
        if cur > 0 and pos:
            p = sum(1 for x in pos if x <= cur) / len(pos)
            subs["PE分位"] = 100.0 if p <= V["pe_pctl_cheap"] else (65.0 if p <= V["pe_pctl_fair"] else 30.0)
            if growth and growth > 0:
                peg = cur / growth
                subs["PEG"] = 100.0 if peg < V["peg_cheap"] else (60.0 if peg < 2 else 30.0)
        elif cur <= 0:
            subs["PE分位"] = 25.0
    pb = [to_float(x) for x in sub.get("市净率", pd.Series()).tolist()]
    pb = [x for x in pb if x is not None]
    if pb:
        cur = pb[-1]
        pos = [x for x in pb if x > 0]
        if cur > 0 and pos:
            p = sum(1 for x in pos if x <= cur) / len(pos)
            subs["PB分位"] = 100.0 if p <= V["pb_pctl_cheap"] else (65.0 if p <= 0.6 else 30.0)
    valid = {k: v for k, v in subs.items() if v is not None}
    return sum(valid.values()) / len(valid) if valid else None


def score_timing(ctx, i):
    """i 为 px 的行号(asof 当日)。"""
    px = ctx["px"]
    c = [to_float(x) for x in px["收盘"].iloc[:i + 1].tolist() if to_float(x) is not None]
    if len(c) < T["ma_long"] + 11:
        return None
    vol = [to_float(x) for x in px["成交量"].iloc[:i + 1].tolist()] if "成交量" in px.columns else []
    last = c[-1]
    ma_s, ma_l = _ma(c, T["ma_short"]), _ma(c, T["ma_long"])
    ma_lp = _ma(c[:-10], T["ma_long"])
    subs = {}
    if ma_s and ma_l:
        bull = last > ma_s > ma_l and (ma_lp is None or ma_l > ma_lp)
        subs["趋势"] = 100.0 if bull else (60.0 if last > ma_l else 25.0)
    if vol and len(vol) > T["vol_ma"]:
        ratio = (np.mean(vol[-3:]) / _ma(vol, T["vol_ma"])) if _ma(vol, T["vol_ma"]) else None
        high20 = max(c[-20:])
        if last >= high20 * 0.99 and ratio and ratio >= T["breakout_vol_ratio"]:
            subs["量价"] = 95.0
        elif ratio and ratio < 0.8 and ma_s and last > ma_s:
            subs["量价"] = 75.0
        else:
            subs["量价"] = 55.0
    if ma_s:
        dev = (last - ma_s) / ma_s
        subs["进场点位"] = 90.0 if -0.03 <= dev <= 0.05 else (35.0 if dev > 0.15 else 65.0)
    valid = {k: v for k, v in subs.items() if v is not None}
    return sum(valid.values()) / len(valid) if valid else None


def score_industry(ctx, asof, i):
    px, idx = ctx["px"], ctx["idx"]
    if idx is None:
        return None
    c = [to_float(x) for x in px["收盘"].iloc[:i + 1].tolist() if to_float(x) is not None]
    s = idx[idx.index <= asof]
    if len(c) <= 61 or len(s) <= 61:
        return None
    sc = [to_float(x) for x in s.values if to_float(x) is not None]
    rs = (c[-1] / c[-61] - 1) - (sc[-1] / sc[-61] - 1)
    return clamp(60 + rs * 100 * 2)


# ───────────────────────── 单股回测 ─────────────────────────
def backtest_stock(ctx, start, horizon):
    px = ctx["px"]
    dates = px["dt"]
    # 月末再平衡点(每月最后一个交易日)
    month_end = px.groupby(dates.dt.to_period("M")).tail(1).index.tolist()
    rows = []
    for i in month_end:
        asof = dates.iloc[i]
        if asof < pd.Timestamp(start):
            continue
        if i + horizon >= len(px):
            continue
        m = score_market(ctx, asof)
        gate = m[1] if m else "UNKNOWN"
        mkt = m[0] if m else None
        f = score_fundamental(ctx, asof)
        fund, growth = (f if f else (None, None))
        val = score_valuation(ctx, asof, growth)
        tim = score_timing(ctx, i)
        ind = score_industry(ctx, asof, i)
        layers = {"market": mkt, "industry": ind, "fundamental": fund,
                  "valuation": val, "timing": tim}
        num = den = 0.0
        for k, w in W.items():
            if layers[k] is not None:
                num += layers[k] * w
                den += w
        if den == 0:
            continue
        total = num / den
        if gate == "CLOSED" and total > config.MARKET_CLOSED_CAP:
            total = config.MARKET_CLOSED_CAP
        elif gate == "HALF" and total > config.MARKET_HALF_CAP:
            total = config.MARKET_HALF_CAP
        # 前向收益(绝对 + 超额)
        p0 = to_float(px["收盘"].iloc[i])
        p1 = to_float(px["收盘"].iloc[i + horizon])
        if not p0 or not p1:
            continue
        fwd = p1 / p0 - 1
        exc = fwd
        if ctx["idx"] is not None:
            si = ctx["idx"][ctx["idx"].index <= asof]
            sj_dt = dates.iloc[i + horizon]
            sj = ctx["idx"][ctx["idx"].index <= sj_dt]
            if len(si) and len(sj):
                i0, i1 = to_float(si.values[-1]), to_float(sj.values[-1])
                if i0 and i1:
                    exc = fwd - (i1 / i0 - 1)
        rows.append({"asof": asof, "total": total, "gate": gate,
                     "fwd": fwd, "exc": exc})
    return pd.DataFrame(rows)


def _spearman(a, b):
    a, b = pd.Series(list(a)), pd.Series(list(b))
    if len(a) < 3:
        return float("nan")
    return a.rank().corr(b.rank())   # 排名的皮尔逊相关 = 斯皮尔曼,免 scipy 依赖


def _bucket(t):
    if t >= config.BUY_SCORE:
        return "BUY(≥75)"
    if t >= config.WATCH_SCORE:
        return "WATCH(60-75)"
    return "PASS(<60)"


def _max_drawdown(equity):
    peak, mdd = equity[0], 0.0
    for v in equity:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    return mdd


def _metrics(rets):
    rets = [r for r in rets if r is not None]
    if not rets:
        return None
    eq, v = [1.0], 1.0
    for r in rets:
        v *= (1 + r)
        eq.append(v)
    n = len(rets)
    return {"n月": n, "累计": v - 1, "年化": v ** (12.0 / n) - 1,
            "月胜率": sum(1 for r in rets if r > 0) / n,
            "月均": sum(rets) / n, "最大回撤": _max_drawdown(eq)}


def portfolio_sim(pool, thr):
    """按月调仓组合:每月持有 total>=thr 的股票等权(horizon≈21=1个月)。
    对比:同月全样本等权(universe beta)。返回各策略指标。"""
    pool = pool.copy()
    pool["ym"] = pool["asof"].dt.to_period("M")
    strat, allw, cover = [], [], []
    for ym in sorted(pool["ym"].unique()):
        g = pool[pool["ym"] == ym]
        sel = g[g["total"] >= thr]
        if len(sel) == 0:
            continue
        strat.append(sel["fwd"].mean())
        allw.append(g["fwd"].mean())
        cover.append(len(sel))
    return {"BUY组合": _metrics(strat), "等权全市场": _metrics(allw),
            "平均持仓数": round(sum(cover) / len(cover), 1) if cover else 0,
            "有持仓月数": len(cover)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codes", nargs="*")
    ap.add_argument("--start", default="2019-01")
    ap.add_argument("--horizon", type=int, default=60, help="前向交易日数")
    ap.add_argument("--sample", type=int, default=0,
                    help=">0 时从全市场随机抽样这么多只(含中小盘),忽略 codes")
    ap.add_argument("--seed", type=int, default=42, help="抽样随机种子(可复现)")
    ap.add_argument("--exclude-st", action="store_true",
                    help="抽样时剔除当前名称含 ST/退 的股票(贴近线上一票否决)")
    ap.add_argument("--portfolio", action="store_true",
                    help="组合模拟:每月持有 BUY 股等权,输出年化/胜率/回撤(建议配 --horizon 21)")
    args = ap.parse_args()
    set_verbose(False)

    if args.sample > 0:
        import random
        lst = ds.all_a_codes()
        if lst is None:
            print("无法获取全市场清单")
            return
        col = "code" if "code" in lst.columns else lst.columns[0]
        ncol = "name" if "name" in lst.columns else (lst.columns[1] if lst.shape[1] > 1 else None)
        pool_codes = lst[col].astype(str).tolist()
        if args.exclude_st and ncol:
            names = lst[ncol].astype(str).tolist()
            pool_codes = [c for c, n in zip(pool_codes, names)
                          if "ST" not in n.upper() and "退" not in n]
        random.seed(args.seed)
        codes = [normalize_code(c) for c in random.sample(pool_codes, min(args.sample, len(pool_codes)))]
        print(f"全市场随机抽样 {len(codes)} 只(seed={args.seed}"
              f"{',已剔ST' if args.exclude_st else ''}),候选池 {len(pool_codes)} 只")
    else:
        codes = [normalize_code(c) for c in args.codes] or DEFAULT_UNIVERSE
    H = args.horizon

    allrows = []
    per_stock = []
    loaded = 0
    for code in codes:
        ctx = load(code)
        if ctx is None:
            continue
        df = backtest_stock(ctx, args.start, H)
        if df.empty:
            continue
        loaded += 1
        df["code"] = code
        allrows.append(df)
        ic = _spearman(df["total"], df["exc"])
        buy = df[df["total"] >= config.BUY_SCORE]["exc"]
        per_stock.append({
            "code": code, "样本": len(df),
            "IC(超额)": round(ic, 2) if pd.notna(ic) else None,
            "BUY档超额均值": round(buy.mean(), 3) if len(buy) else None,
            "BUY档样本": len(buy),
        })

    if not allrows:
        print("无数据")
        return
    pool = pd.concat(allrows, ignore_index=True)
    pool["bucket"] = pool["total"].map(_bucket)

    print("=" * 70)
    print(f" 时点回测  前向{H}交易日  样本期 {args.start}~  共 {len(pool)} 个观测")
    print(f" 标的:{', '.join(codes)}")
    print("=" * 70)

    print("\n【分档前向收益(超额=个股−沪深300)】")
    print(f"{'档位':<14}{'样本':>6}{'绝对收益均值':>12}{'超额均值':>10}{'超额中位':>10}{'胜率(超额>0)':>12}")
    for b in ["BUY(≥75)", "WATCH(60-75)", "PASS(<60)"]:
        g = pool[pool["bucket"] == b]
        if len(g):
            print(f"{b:<14}{len(g):>6}{g['fwd'].mean():>12.2%}{g['exc'].mean():>10.2%}"
                  f"{g['exc'].median():>10.2%}{(g['exc']>0).mean():>12.1%}")
    base = pool["exc"]
    print(f"{'全样本基准':<14}{len(pool):>6}{pool['fwd'].mean():>12.2%}{base.mean():>10.2%}"
          f"{base.median():>10.2%}{(base>0).mean():>12.1%}")

    ic_all = _spearman(pool["total"], pool["exc"])
    print(f"\n【整体 IC】 score vs 前向{H}日超额收益 的 Spearman 相关 = "
          f"{ic_all:.3f}  ({'有正向预测力' if ic_all>0.03 else '几乎无预测力' if abs(ic_all)<=0.03 else '反向'})")

    pdf = pd.DataFrame(per_stock)
    print(f"\n【载入 {loaded} 只 / 请求 {len(codes)} 只】")
    if loaded <= 20:
        print("\n【分股票】")
        print(pdf.to_string(index=False))
    else:
        ics = pdf["IC(超额)"].dropna()
        print("\n【分股票 IC 分布】")
        print(f"  IC 均值 {ics.mean():.3f}  中位 {ics.median():.3f}  "
              f">0 占比 {(ics>0).mean():.1%}  (n={len(ics)})")
        print(f"  BUY档超额>大盘的股票占比:"
              f"{(pdf['BUY档超额均值'].dropna()>0).mean():.1%}")

    print("\n" + "-" * 70)
    note = ("⚠ 局限:①随机抽样仅含**当前在市**股票,仍有幸存偏差(已退市的没纳入);"
            if args.sample > 0 else
            "⚠ 局限:①标的是人工挑的知名幸存股(选择/幸存偏差,IC 偏乐观);")
    print(note + "②月度重叠样本有自相关,统计显著性被高估;③未计交易成本/冲击;"
          "④单股信号非组合,无风险中性化。结论只作逻辑有效性的方向性参考,不可外推为实盘收益。")

    if args.portfolio:
        ps = portfolio_sim(pool, config.BUY_SCORE)
        print("\n" + "=" * 70)
        print(f" 组合模拟(每月持 BUY≥{config.BUY_SCORE} 等权,前向{H}日≈持有期)"
              f"  平均持仓 {ps['平均持仓数']} 只 / {ps['有持仓月数']} 个月")
        print("=" * 70)
        print(f"{'策略':<14}{'累计收益':>10}{'年化':>10}{'月胜率':>9}{'月均':>9}{'最大回撤':>10}")
        for name in ["BUY组合", "等权全市场"]:
            m = ps[name]
            if m:
                print(f"{name:<14}{m['累计']:>10.1%}{m['年化']:>10.1%}{m['月胜率']:>9.1%}"
                      f"{m['月均']:>9.2%}{m['最大回撤']:>10.1%}")
        print("注:已扣前向重叠近似;未扣交易成本(双边约0.1-0.3%/次会进一步拉低)。"
              "\n'BUY组合'减'等权全市场'≈算法相对自身股票池的择股超额;若两者接近,说明算法没选出比随便买更好的票。")


if __name__ == "__main__":
    main()
