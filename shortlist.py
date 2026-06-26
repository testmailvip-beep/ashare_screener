#!/usr/bin/env python3
"""选股筛选器(候选清单)—— 落地"算法只做筛选+排雷"的结论。

只用回测验证为正 IC 的两层:估值(权重 0.65)+ 基本面(0.35),
**砍掉有害的动量层**(市场/行业/择时,IC 为负)。再过一票否决排雷。
市场环境只作为顶部"现在适不适合买"的风控提示,不计入选股分。

输出:按"价值+质量"打分排序的候选清单,供你深研后买入持有(非择时信号)。

用法:
  python shortlist.py 600519 000858 ...     # 给定股票打分排序
  python shortlist.py --sample 150           # 全市场随机抽样筛选,输出 top 名单
  python shortlist.py --sample 150 --top 20 --seed 7
"""
from __future__ import annotations
import argparse
import random

import config
from ashare import market, fundamental, valuation, filters, datasource as ds
from ashare.utils import normalize_code, set_verbose

# 权重来自 optimize.py 的样本外验证:估值最强、基本面其次,动量层有害已剔除
VAL_W, FUND_W = 0.65, 0.35


def score_one(code):
    veto = filters.evaluate(code)
    fund = fundamental.evaluate(code)
    pg = fund["raw"].get("扣非净利同比%") or fund["raw"].get("归母净利同比%")
    val = valuation.evaluate(code, profit_growth=pg)

    fs, vs = fund.get("score"), val.get("score")
    num = den = 0.0
    if vs is not None:
        num += vs * VAL_W; den += VAL_W
    if fs is not None:
        num += fs * FUND_W; den += FUND_W
    total = round(num / den, 1) if den else None

    return {
        "code": code, "name": veto["checks"].get("名称"),
        "total": total, "val": vs, "fund": fs,
        "PE分位": val["raw"].get("PE历史分位"), "PE": val["raw"].get("PE(动)"),
        "ROE": fund["raw"].get("ROE%"), "营收YoY": fund["raw"].get("营收同比%"),
        "现金流/净利": fund["raw"].get("现金流/净利"),
        "veto": veto["veto"], "veto_why": veto["reasons"],
        "unchecked": veto.get("unchecked", []),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codes", nargs="*")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--clean", action="store_true",
                    help="卫星模式:剔除价值陷阱(营收负增长/ROE异常/现金流差),只留便宜+真质量+成长")
    args = ap.parse_args()
    set_verbose(False)

    if args.sample > 0:
        lst = ds.all_a_codes()
        if lst is None:
            print("无法获取全市场清单"); return
        col = "code" if "code" in lst.columns else lst.columns[0]
        ncol = "name" if "name" in lst.columns else lst.columns[1]
        pool = [c for c, n in zip(lst[col].astype(str), lst[ncol].astype(str))
                if "ST" not in n.upper() and "退" not in n]
        random.seed(args.seed)
        codes = [normalize_code(c) for c in random.sample(pool, min(args.sample, len(pool)))]
    else:
        codes = [normalize_code(c) for c in args.codes]
    if not codes:
        print("用法:python shortlist.py <代码...>  或  --sample N"); return

    # 大盘风控提示(只提示,不参与选股)
    mkt = market.evaluate()
    gate = {"OPEN": "适合(闸门全开)", "HALF": "谨慎/半仓(半开)",
            "CLOSED": "建议空仓(关闭)", "UNKNOWN": "未知"}.get(mkt.get("gate"), "?")
    print(f"【大盘风控】当前 {gate}  —— 这只决定仓位轻重/要不要等,不决定选哪只\n")

    rows = []
    for code in codes:
        try:
            rows.append(score_one(code))
        except Exception as e:
            print(f"  {code} 失败: {str(e)[:50]}")

    scored = [r for r in rows if r["total"] is not None and not r["veto"]]
    vetoed = [r for r in rows if r["veto"]]

    # 卫星模式:剔除"便宜但烂"的价值陷阱
    dropped = []
    if args.clean:
        kept = []
        for r in scored:
            rev, roe, cf = r["营收YoY"], r["ROE"], r["现金流/净利"]
            why = None
            if rev is not None and rev < 0:
                why = f"营收{rev:.0f}%(在衰退)"
            elif roe is not None and (roe > 60 or roe < 5):
                why = f"ROE{roe:.0f}%(异常/太弱)"
            elif cf is not None and cf < 0.3:
                why = f"现金流/利{cf:.2f}(利润不实)"
            (dropped if why else kept).append((r, why) if why else r)
        scored = kept

    scored.sort(key=lambda x: x["total"], reverse=True)

    print("=" * 92)
    title = "卫星候选(便宜+真质量+成长,已剔价值陷阱)" if args.clean else "候选清单(价值+基本面,已排雷)"
    print(f" {title}  载入{len(rows)}/{len(codes)}  显示 top {min(args.top, len(scored))}")
    print("=" * 92)
    print(f"{'排名':<4}{'代码':<8}{'名称':<9}{'总分':>6}{'估值':>6}{'基本面':>7}"
          f"{'PE分位':>7}{'ROE%':>7}{'营收YoY':>8}{'现金流/利':>9}  风险")
    for i, r in enumerate(scored[:args.top], 1):
        flags = []
        if r["unchecked"]:
            flags.append("质押未核")
        cf = r["现金流/净利"]
        if cf is not None and cf < 0.5:
            flags.append("现金流差")
        pep = r["PE分位"]
        if pep is not None and pep > 0.9:
            flags.append("估值极高")
        pe_s = f"{pep:.0%}" if pep is not None else "—"
        roe_s = f"{r['ROE']:.1f}" if r["ROE"] is not None else "—"
        rev_s = f"{r['营收YoY']:.0f}%" if r["营收YoY"] is not None else "—"
        cf_s = f"{cf:.2f}" if cf is not None else "—"
        print(f"{i:<4}{r['code']:<8}{(r['name'] or ''):<9}{r['total']:>6}"
              f"{(r['val'] or 0):>6.0f}{(r['fund'] or 0):>7.0f}{pe_s:>7}{roe_s:>7}"
              f"{rev_s:>8}{cf_s:>9}  {'/'.join(flags)}")

    if args.clean and dropped:
        print(f"\n🗑 价值陷阱剔除 {len(dropped)} 只:" +
              ", ".join(f"{r['name'] or r['code']}({why})" for r, why in dropped[:10]))
    if vetoed:
        print(f"\n⛔ 一票否决剔除 {len(vetoed)} 只:" +
              ", ".join(f"{r['name'] or r['code']}({r['veto_why'][0] if r['veto_why'] else ''})"
                        for r in vetoed[:8]))

    print("\n" + "-" * 92)
    print("用法说明:这是'价值+质量'候选清单,**不是买入信号**。正确用法——")
    print("  1) 从清单挑你看得懂的公司 → 2) 人工深研生意/行业/风险 → 3) 买入并长期持有,少折腾")
    print("  · 总分高=又便宜又健康;但'估值极高/现金流差'的flag要警惕(贵或利润不实)")
    print("  · 大盘风控关闭时,宁可空仓等待,而不是硬买清单里的票")
    print("⚠ 仅当前在市股、未扣交易成本;算法只负责缩小范围和排雷,赚钱靠你的判断。")


if __name__ == "__main__":
    main()
