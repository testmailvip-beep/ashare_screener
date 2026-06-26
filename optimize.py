#!/usr/bin/env python3
"""数据驱动的权重优化 + 样本外验证。

流程:
  1. 建面板:每只股每月,记录五层各自得分 + 前向超额收益(时点正确,复用 backtest 逻辑)
  2. 分因子 IC:每层单独算 Spearman IC,看谁正(有用)谁负(有害)
  3. 优化权重:w_i ∝ max(0, IC_i),负 IC 因子直接砍掉
  4. 样本外验证:用前 60% 时间段算权重,在后 40% 测试,对比原权重 vs 优化权重的 IC/分档收益
     —— 这一步是关键:能不能在没见过的数据上更好,才算真优化,而非过拟合

用法:python optimize.py [--sample 120] [--seed 42] [--start 2017-01] [--horizon 21]
"""
from __future__ import annotations
import argparse

import numpy as np
import pandas as pd

import config
from ashare import datasource as ds
from ashare.utils import to_float, normalize_code, set_verbose
from backtest import (load, score_market, score_fundamental, score_valuation,
                      score_timing, score_industry, _spearman, _metrics, DEFAULT_UNIVERSE)

LAYERS = ["market", "industry", "fundamental", "valuation", "timing"]


def build_panel(codes, start, horizon):
    rows = []
    loaded = 0
    for code in codes:
        ctx = load(code)
        if ctx is None:
            continue
        loaded += 1
        px = ctx["px"]
        dates = px["dt"]
        month_end = px.groupby(dates.dt.to_period("M")).tail(1).index.tolist()
        for i in month_end:
            asof = dates.iloc[i]
            if asof < pd.Timestamp(start) or i + horizon >= len(px):
                continue
            m = score_market(ctx, asof)
            f = score_fundamental(ctx, asof)
            fund, growth = (f if f else (None, None))
            row = {
                "code": code, "asof": asof,
                "market": m[0] if m else None,
                "fundamental": fund,
                "valuation": score_valuation(ctx, asof, growth),
                "timing": score_timing(ctx, i),
                "industry": score_industry(ctx, asof, i),
            }
            p0 = to_float(px["收盘"].iloc[i])
            p1 = to_float(px["收盘"].iloc[i + horizon])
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
            row["exc"] = exc
            row["fwd"] = fwd
            rows.append(row)
    return pd.DataFrame(rows), loaded


def factor_ic(panel):
    return {f: _spearman(panel[f].dropna(), panel.loc[panel[f].notna(), "exc"])
            for f in LAYERS}


def weights_from_ic(ic):
    pos = {f: max(0.0, (v if v is not None and not np.isnan(v) else 0.0)) for f, v in ic.items()}
    s = sum(pos.values())
    if s == 0:
        return {f: 1.0 / len(LAYERS) for f in LAYERS}
    return {f: pos[f] / s for f in LAYERS}


def composite(panel, weights):
    """按权重合成(缺失层不计权,按可用权重归一),返回 Series。"""
    out = []
    for _, r in panel.iterrows():
        num = den = 0.0
        for f in LAYERS:
            v = r[f]
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                num += v * weights[f]
                den += weights[f]
        out.append(num / den if den else np.nan)
    return pd.Series(out, index=panel.index)


def topq_excess(panel, score, q=0.2):
    """每月取分数最高的 q 分位组合,返回其前向超额均值/中位/胜率/月数。"""
    df = panel.copy()
    df["score"] = score
    df = df.dropna(subset=["score"])
    picks = []
    for ym, g in df.groupby(df["asof"].dt.to_period("M")):
        if len(g) < 3:
            continue
        thr = g["score"].quantile(1 - q)
        sel = g[g["score"] >= thr]
        picks.append(sel["exc"].mean())
    picks = [p for p in picks if p is not None and not np.isnan(p)]
    if not picks:
        return None
    return {"月数": len(picks), "超额均值": np.mean(picks),
            "超额中位": np.median(picks), "月胜率": np.mean([p > 0 for p in picks])}


def topn_portfolio(panel, score, n):
    """每月按 score 选 top-n 等权,月度调仓。返回绝对/超额两套指标。"""
    df = panel.copy()
    df["s"] = score
    df = df.dropna(subset=["s"])
    abs_r, exc_r, cnt = [], [], []
    for ym, g in df.groupby(df["asof"].dt.to_period("M")):
        sel = g.nlargest(n, "s")
        if len(sel) == 0:
            continue
        abs_r.append(sel["fwd"].mean())
        exc_r.append(sel["exc"].mean())
        cnt.append(len(sel))
    return _metrics(abs_r), _metrics(exc_r), (sum(cnt) / len(cnt) if cnt else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default="2017-01")
    ap.add_argument("--horizon", type=int, default=21)
    args = ap.parse_args()
    set_verbose(False)

    # 股票池:随机抽样 ∪ 蓝筹(尽量复用已缓存)
    import random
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

    print(f"建面板:{len(codes)} 只候选,前向{args.horizon}日,样本期{args.start}~")
    panel, loaded = build_panel(codes, args.start, args.horizon)
    print(f"载入 {loaded} 只,面板 {len(panel)} 行")
    if len(panel) < 200:
        print("样本太少,结论不稳")

    # ── 1. 全样本分因子 IC ──
    ic_all = factor_ic(panel)
    print("\n【分因子 IC(全样本,正=有用 负=有害)】")
    for f in LAYERS:
        v = ic_all[f]
        tag = "✓有用" if (v and v > 0.02) else ("✗有害" if (v and v < -0.02) else "·中性")
        print(f"  {f:<12} IC={v:+.3f}  {tag}")

    # ── 2. 样本外验证:时间切分 train/test ──
    panel = panel.sort_values("asof").reset_index(drop=True)
    cut = panel["asof"].quantile(0.6)
    train = panel[panel["asof"] <= cut]
    test = panel[panel["asof"] > cut]
    print(f"\n训练段 {train['asof'].min().date()}~{train['asof'].max().date()} ({len(train)}行) | "
          f"测试段 {test['asof'].min().date()}~{test['asof'].max().date()} ({len(test)}行)")

    ic_train = factor_ic(train)
    w_opt = weights_from_ic(ic_train)
    w_orig = {f: config.WEIGHTS[f] / sum(config.WEIGHTS.values()) for f in LAYERS}

    print("\n【权重对比】")
    print(f"{'因子':<12}{'原权重':>10}{'训练段IC':>10}{'优化权重':>10}")
    for f in LAYERS:
        print(f"  {f:<10}{w_orig[f]*100:>9.0f}%{ic_train[f]:>+10.3f}{w_opt[f]*100:>9.0f}%")

    # ── 3. 在测试段比较两套权重 ──
    print("\n【样本外(测试段)效果对比】")
    for name, w in [("原权重", w_orig), ("优化权重", w_opt)]:
        sc = composite(test, w)
        ic = _spearman(sc.dropna(), test.loc[sc.notna(), "exc"])
        tq = topq_excess(test, sc)
        line = f"  {name}: 整体IC={ic:+.3f}"
        if tq:
            line += (f"  |  前20%组合: 超额均值{tq['超额均值']:+.2%} "
                     f"中位{tq['超额中位']:+.2%} 月胜率{tq['月胜率']:.0%} (n={tq['月数']})")
        print(line)

    print("\n" + "-" * 70)
    print("⚠ 解读:只有'优化权重'在**测试段(没参与算权重的数据)**上 IC/超额明显高于"
          "'原权重',才算真优化。若两者接近或优化更差,说明因子本身没信息,调权重也救不了。"
          "样本仍有幸存偏差+月度自相关,数字偏乐观。")

    # ── 4. 集中持仓(3/5 只)样本外回测:训练段权重 → 测试段每月选 top-N ──
    print("\n" + "=" * 70)
    print(" 集中持仓样本外回测(测试段,每月调仓,训练段权重)")
    print("=" * 70)
    print(f"{'策略':<22}{'年化':>9}{'月胜率':>8}{'最大回撤':>9}{'年化超额':>9}")
    for n in (3, 5):
        for name, w in [(f"优化权重 top{n}", w_opt), (f"原权重 top{n}", w_orig)]:
            sc = composite(test, w)
            m_abs, m_exc, avg = topn_portfolio(test.assign(), sc, n)
            if m_abs:
                print(f"{name:<22}{m_abs['年化']:>9.1%}{m_abs['月胜率']:>8.0%}"
                      f"{m_abs['最大回撤']:>9.1%}{m_exc['年化']:>9.1%}")
    # 基准:等权全部
    sc_all = pd.Series(1.0, index=test.index)
    mb, mbe, _ = topn_portfolio(test.assign(), sc_all, 9999)
    if mb:
        print(f"{'等权全部(基准)':<20}{mb['年化']:>9.1%}{mb['月胜率']:>8.0%}"
              f"{mb['最大回撤']:>9.1%}{mbe['年化']:>9.1%}")
    print("\n⚠ 关键caveat:股票池仅 ~45 只**当前在市幸存股**,top-3/5 从幸存者里挑,"
          "绝对收益严重偏高、不可外推;**年化超额(vs 大盘)**比绝对收益更可信,但同样偏乐观。"
          "真要定论需纳入退市股 + walk-forward 多次验证。")


if __name__ == "__main__":
    main()
