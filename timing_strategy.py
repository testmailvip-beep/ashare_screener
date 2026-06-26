#!/usr/bin/env python3
"""单股择时交易回测:明确的进场/出场规则,输出每笔交易的买卖点与盈亏,
对比"一直拿着(buy&hold)"。回答"什么时候买、什么时候卖、到底赚不赚"。

规则(纯价格轨迹,不含消息):
  进场(空仓时):收盘 > MA20 且 MA20 > MA60(确认上升趋势)
  出场(持仓时,满足其一):
    - 趋势破位:收盘 < MA20
    - 移动止盈:从持仓期最高点回落 > trail(默认12%)
    - 止损:相对买入价跌 > stop(默认8%)
  每笔扣双边交易成本(默认 0.2%/round-trip)。

用法:python timing_strategy.py [代码...] [--stop 0.08] [--trail 0.12] [--cost 0.002] [--start 2016-06]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

from ashare import datasource as ds
from ashare.utils import to_float, normalize_code, set_verbose

DEFAULT = ["688981", "300308", "300502", "600309", "688120"]
NAME = {"688981": "中芯国际", "300308": "中际旭创", "300502": "新易盛",
        "600309": "万华化学", "688120": "华海清科"}


def run_one(code, start, stop, trail, cost):
    px = ds.stock_hist_full(code)
    if px is None or "收盘" not in px.columns:
        return None
    px = px.copy()
    px["dt"] = pd.to_datetime(px["日期"], errors="coerce")
    px = px.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    px = px[px["dt"] >= pd.Timestamp(start)].reset_index(drop=True)
    c = px["收盘"].map(to_float).values
    if len(c) < 70:
        return None
    ma20 = pd.Series(c).rolling(20).mean().values
    ma60 = pd.Series(c).rolling(60).mean().values

    trades = []
    pos = False
    entry_px = peak = 0.0
    entry_dt = None
    for i in range(60, len(c)):
        price = c[i]
        if not pos:
            if price > ma20[i] and ma20[i] > ma60[i]:
                pos, entry_px, peak, entry_dt = True, price, price, px["dt"].iloc[i]
        else:
            peak = max(peak, price)
            exit_now = (price < ma20[i] or price <= peak * (1 - trail)
                        or price <= entry_px * (1 - stop))
            if exit_now or i == len(c) - 1:
                ret = price / entry_px - 1 - cost
                trades.append({"buy": entry_dt.date(), "sell": px["dt"].iloc[i].date(),
                               "ret": ret, "hold_d": (px["dt"].iloc[i] - entry_dt).days})
                pos = False

    bh = c[-1] / c[0] - 1
    yrs = (px["dt"].iloc[-1] - px["dt"].iloc[0]).days / 365.25
    if not trades:
        return {"code": code, "trades": 0, "bh": bh}
    rets = [t["ret"] for t in trades]
    eq = np.prod([1 + r for r in rets]) - 1
    win = np.mean([r > 0 for r in rets])
    days_in = sum(t["hold_d"] for t in trades)
    total_days = (px["dt"].iloc[-1] - px["dt"].iloc[0]).days
    return {
        "code": code, "trades": len(trades), "win": win,
        "avg": np.mean(rets), "med": np.median(rets),
        "strat_total": eq, "strat_cagr": (1 + eq) ** (1 / yrs) - 1 if yrs > 0 else None,
        "bh": bh, "bh_cagr": (1 + bh) ** (1 / yrs) - 1 if yrs > 0 and bh > -1 else None,
        "in_mkt": days_in / total_days if total_days else 0,
        "trade_list": trades,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codes", nargs="*")
    ap.add_argument("--start", default="2016-06")
    ap.add_argument("--stop", type=float, default=0.08)
    ap.add_argument("--trail", type=float, default=0.12)
    ap.add_argument("--cost", type=float, default=0.002)
    ap.add_argument("--show", action="store_true", help="逐笔列出交易")
    args = ap.parse_args()
    set_verbose(False)
    codes = [normalize_code(c) for c in args.codes] or DEFAULT

    print("=" * 78)
    print(f" 择时交易回测  进场:站上MA20且MA20>MA60  出场:破MA20/回撤{args.trail:.0%}/止损{args.stop:.0%}")
    print(f" 样本 {args.start}~  每笔扣成本{args.cost:.1%}  (纯价格,不含消息)")
    print("=" * 78)
    print(f"{'股票':<12}{'交易数':>6}{'胜率':>7}{'单笔均值':>9}{'策略累计':>10}{'策略年化':>9}"
          f"{'持有累计':>10}{'持有年化':>9}{'在场占比':>8}")
    rows = []
    for code in codes:
        r = run_one(code, args.start, args.stop, args.trail, args.cost)
        if r is None:
            print(f"{NAME.get(code,code):<12} 数据缺失")
            continue
        rows.append(r)
        nm = f"{NAME.get(code,code)}"
        if r["trades"] == 0:
            print(f"{nm:<12}{'0':>6}{'—':>7}{'—':>9}{'—':>10}{'—':>9}"
                  f"{r['bh']:>10.0%}{'':>9}")
            continue
        print(f"{nm:<12}{r['trades']:>6}{r['win']:>7.0%}{r['avg']:>9.1%}"
              f"{r['strat_total']:>10.0%}{r['strat_cagr']:>9.1%}"
              f"{r['bh']:>10.0%}{r['bh_cagr']:>9.1%}{r['in_mkt']:>8.0%}")
        if args.show:
            for t in r["trade_list"]:
                print(f"      {t['buy']} → {t['sell']}  {t['ret']:+.1%}  ({t['hold_d']}天)")

    # 汇总:策略 vs 买入持有,谁赢
    valid = [r for r in rows if r.get("trades")]
    if valid:
        beat = sum(1 for r in valid if r["strat_total"] > r["bh"])
        print("-" * 78)
        print(f" 策略跑赢'一直拿着'的:{beat}/{len(valid)} 只  |  "
              f"策略平均年化 {np.mean([r['strat_cagr'] for r in valid]):.1%} "
              f"vs 持有平均年化 {np.mean([r['bh_cagr'] for r in valid]):.1%}")
    print("\n⚠ 局限:仅当前在市股(幸存偏差,持有收益被高估);未计滑点/涨跌停无法成交;"
          "单股低 breadth,结果含大量运气。这是'按规则择时'的历史复盘,不预示未来。")


if __name__ == "__main__":
    main()
