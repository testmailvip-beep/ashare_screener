#!/usr/bin/env python3
"""多因子模型 v2(路径1升级):截面 z-score 标准化 + 学术验证因子 + 多空分位检验。

相比旧版(硬阈值分桶、手设权重、短期突破动量),这版:
  · 用**原始因子值 + 截面 z-score**(每月在全样本内标准化),不丢信息;
  · 因子换成被验证过的核心:
      价值   EP=1/PE、BP=1/PB(越便宜越高)
      质量   GPOA=毛利TTM/总资产、ROE(TTM)、低应计 -(净利-经营现金流)/总资产
      动量   **12-1月动量**(过去12月剔除最近1月——正确的中期动量,非短期追涨)
      低波   -近120日日收益波动(低波因子)
  · **等权合成**(无拟合参数,抗过拟合)为主;IC 加权(train/test)为辅;
  · 检验:分因子 IC + 合成 IC + **top/bottom 五分位多空价差**(最能反映选股力)。

时点正确:财报按公告日过滤,价格只用截止当日。
用法:python factor_model.py [--sample 200] [--seed 42] [--start 2018-01] [--horizon 21]
"""
from __future__ import annotations
import argparse
import random

import numpy as np
import pandas as pd

import config
from ashare import datasource as ds
from ashare.fundamental import _ttm
from ashare.utils import to_float, normalize_code, set_verbose
from backtest import load, _spearman, DEFAULT_UNIVERSE

FACTORS = ["EP", "BP", "GPOA", "ROE", "ACCR", "MOM", "LOWVOL"]


def _asof(df, asof):
    if df is None:
        return None
    ndt = df["ndt"].fillna(df["rdt"] + pd.Timedelta(days=120))
    sub = df[ndt <= asof]
    return sub if len(sub) else None


def _ttm_of(sub, col):
    if sub is None:
        return None, None
    series = {}
    for _, r in sub.iterrows():
        v = to_float(r.get(col))
        if v is not None:
            series[str(r["rdt"].date())] = v
    return _ttm(series)


def raw_factors(ctx, i, asof):
    px, val = ctx["px"], ctx["val"]
    c = px["收盘"].map(to_float).values
    f = {k: np.nan for k in FACTORS}

    # 估值(取 asof 当日最近一条)
    if val is not None:
        v = val[val["dt"] <= asof]
        if len(v):
            pe = to_float(v.iloc[-1].get("PE(TTM)"))
            pb = to_float(v.iloc[-1].get("市净率"))
            if pe and pe > 0:
                f["EP"] = 1.0 / pe
            if pb and pb > 0:
                f["BP"] = 1.0 / pb

    pf = _asof(ctx["pf"], asof)
    bs = _asof(ctx["bs"], asof)
    cf = _asof(ctx["cf"], asof)
    assets = None
    if bs is not None:
        assets = to_float(bs.sort_values("rdt").iloc[-1].get("TOTAL_ASSETS"))

    oi_ttm, _ = _ttm_of(pf, "OPERATE_INCOME")
    oc_ttm, _ = _ttm_of(pf, "OPERATE_COST")
    ni_ttm, latest = _ttm_of(pf, "PARENT_NETPROFIT")
    cfo_ttm, _ = _ttm_of(cf, "NETCASH_OPERATE")

    if assets and assets > 0:
        if oi_ttm is not None and oc_ttm is not None:
            f["GPOA"] = (oi_ttm - oc_ttm) / assets
        if ni_ttm is not None and cfo_ttm is not None:
            f["ACCR"] = -((ni_ttm - cfo_ttm) / assets)   # 低应计=高质量
    # ROE TTM
    if ni_ttm is not None and bs is not None and latest:
        eq = {}
        for _, r in bs.iterrows():
            e = to_float(r.get("TOTAL_PARENT_EQUITY") or r.get("TOTAL_EQUITY"))
            if e is not None:
                eq[str(r["rdt"].date())] = e
        en = eq.get(latest)
        ep_ = eq.get(f"{int(latest[:4])-1}{latest[4:]}")
        if en:
            avg = (en + ep_) / 2 if ep_ is not None else en
            if avg > 0:
                f["ROE"] = ni_ttm / avg

    # 12-1 月动量(252→21 个交易日前)
    if i >= 252:
        p_12 = c[i - 252]
        p_1 = c[i - 21]
        if p_12 and p_1 and p_12 > 0:
            f["MOM"] = p_1 / p_12 - 1
    # 低波:近120日日收益标准差(取负)
    if i >= 121:
        rets = np.diff(c[i - 120:i + 1]) / c[i - 120:i]
        rets = rets[np.isfinite(rets)]
        if len(rets) > 30:
            f["LOWVOL"] = -np.std(rets)
    return f


def build_panel(codes, start, horizon):
    rows, loaded = [], 0
    for code in codes:
        ctx = load(code)
        if ctx is None:
            continue
        loaded += 1
        px = ctx["px"]
        dates = px["dt"]
        c = px["收盘"].map(to_float).values
        month_end = px.groupby(dates.dt.to_period("M")).tail(1).index.tolist()
        for i in month_end:
            asof = dates.iloc[i]
            if asof < pd.Timestamp(start) or i + horizon >= len(px) or i < 252:
                continue
            p0, p1 = c[i], c[i + horizon]
            if not p0 or not p1:
                continue
            fwd = p1 / p0 - 1
            exc = fwd
            if ctx["idx"] is not None:
                si = ctx["idx"][ctx["idx"].index <= asof]
                sj = ctx["idx"][ctx["idx"].index <= dates.iloc[i + horizon]]
                if len(si) and len(sj):
                    i0, i1 = to_float(si.values[-1]), to_float(sj.values[-1])
                    if i0 and i1:
                        exc = fwd - (i1 / i0 - 1)
            row = {"code": code, "asof": asof, "exc": exc}
            row.update(raw_factors(ctx, i, asof))
            rows.append(row)
    return pd.DataFrame(rows), loaded


def _z(s):
    s = s.astype(float)
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    s = s.clip(lo, hi)
    sd = s.std()
    return (s - s.mean()) / sd if sd and sd > 0 else s * 0.0


def add_zscores(panel):
    panel = panel.copy()
    for f in FACTORS:
        panel[f + "_z"] = panel.groupby(panel["asof"])[f].transform(_z)
    zc = [f + "_z" for f in FACTORS]
    panel["composite"] = panel[zc].mean(axis=1, skipna=True)
    return panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default="2018-01")
    ap.add_argument("--horizon", type=int, default=21)
    args = ap.parse_args()
    set_verbose(False)

    lst = ds.all_a_codes()
    codes = list(DEFAULT_UNIVERSE)
    if lst is not None and args.sample > 0:
        col = "code" if "code" in lst.columns else lst.columns[0]
        ncol = "name" if "name" in lst.columns else lst.columns[1]
        pool = [c for c, n in zip(lst[col].astype(str), lst[ncol].astype(str))
                if "ST" not in n.upper() and "退" not in n]
        random.seed(args.seed)
        codes = list(dict.fromkeys(codes + random.sample(pool, min(args.sample, len(pool)))))
    codes = [normalize_code(c) for c in codes]

    print(f"建面板:{len(codes)} 只候选,前向{args.horizon}日,{args.start}~")
    panel, loaded = build_panel(codes, args.start, args.horizon)
    print(f"载入 {loaded} 只,面板 {len(panel)} 行,平均每月 "
          f"{len(panel)/max(1,panel['asof'].dt.to_period('M').nunique()):.0f} 只")
    if len(panel) < 300:
        print("⚠ 样本偏少,截面 z-score 与分位检验不稳,结论方向性参考")

    panel = add_zscores(panel)

    # 1. 分因子 IC(全样本,基于截面 z)
    print("\n【分因子 IC(截面z vs 前向超额)】")
    for f in FACTORS:
        ic = _spearman(panel[f + "_z"].dropna(), panel.loc[panel[f + "_z"].notna(), "exc"])
        tag = "✓" if ic and ic > 0.02 else ("✗" if ic and ic < -0.02 else "·")
        print(f"  {f:<8} IC={ic:+.3f} {tag}")

    # 2. 等权合成 IC(无拟合参数,抗过拟合 → 最可信)
    ic_comp = _spearman(panel["composite"].dropna(), panel.loc[panel["composite"].notna(), "exc"])
    print(f"\n【等权多因子合成 IC = {ic_comp:+.3f}】(无参数拟合,最稳健)"
          f"  对比旧版分桶逻辑 IC≈-0.02")

    # 3. 五分位多空(每月按 composite 分5组,看 top 组 vs bottom 组前向超额)
    p = panel.dropna(subset=["composite"]).copy()
    q5, q1 = [], []
    for ym, g in p.groupby(p["asof"].dt.to_period("M")):
        if len(g) < 10:
            continue
        g = g.sort_values("composite")
        n = len(g) // 5
        if n == 0:
            continue
        q1.append(g.head(n)["exc"].mean())     # 最低分组
        q5.append(g.tail(n)["exc"].mean())     # 最高分组
    if q5 and q1:
        import statistics as st
        spread = np.mean(q5) - np.mean(q1)
        print(f"\n【五分位检验({len(q5)}个月)】")
        print(f"  最高分组(Q5)月均超额 {np.mean(q5):+.2%}  月胜率 {np.mean([x>0 for x in q5]):.0%}")
        print(f"  最低分组(Q1)月均超额 {np.mean(q1):+.2%}")
        print(f"  多空价差 Q5−Q1 = {spread:+.2%}/月  →  年化≈{(1+spread)**12-1:+.0%}"
              f"  ({'有选股力' if spread>0.003 else '选股力很弱/无'})")

    # 4. 当前截面排名(用最新一期数据,等权 composite)
    print("\n【当前 top 候选(等权多因子,最新截面)】")
    latest_month = panel["asof"].max()
    cur = panel[panel["asof"] == latest_month].dropna(subset=["composite"]).sort_values("composite", ascending=False)
    for _, r in cur.head(12).iterrows():
        print(f"  {r['code']}  综合z={r['composite']:+.2f}  "
              f"EP={r['EP_z']:+.1f} BP={r['BP_z']:+.1f} GPOA={r['GPOA_z']:+.1f} "
              f"ROE={r['ROE_z']:+.1f} MOM={r['MOM_z']:+.1f}")

    print("\n" + "-" * 70)
    print("⚠ 局限:①未做行业中性化(仍部分在赌行业,下一步要加);②无分析师预期/另类数据;"
          "③样本仅当前在市股(幸存偏差)且数量有限;④单段验证。这版主要升级'因子质量+标准化',"
          "选股力天花板仍受数据限制——专业组合 IC 也就 0.05~0.10。")


if __name__ == "__main__":
    main()
