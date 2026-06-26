#!/usr/bin/env python3
"""A 股择股评分系统 —— 命令行入口。

用法:
  python screen.py 600519                 # 评估单只
  python screen.py 600519 000858 300750   # 批量评估并排序
  python screen.py 600519 --policy 10      # 加 +10 政策顺风修正
  python screen.py 600519 --json           # 输出 JSON
  python screen.py --watchlist my.txt      # 从文件读代码(每行一个)
  python screen.py 600519 --quiet          # 关闭抓取日志
"""
from __future__ import annotations
import sys
import json
import argparse

# 让 `import config` / `from ashare import ...` 在项目根目录下生效
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))

from ashare import scoring, market, report
from ashare.utils import set_verbose, normalize_code


def parse_args():
    p = argparse.ArgumentParser(description="A 股择股评分系统")
    p.add_argument("codes", nargs="*", help="股票代码,可多个")
    p.add_argument("--watchlist", help="代码清单文件(每行一个)")
    p.add_argument("--policy", type=float, default=0.0,
                   help="政策/国际形势人工修正 -20~+20(顺风为正)")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    p.add_argument("--quiet", action="store_true", help="关闭抓取日志")
    return p.parse_args()


def _strip_for_json(r):
    """JSON 输出去掉冗长的 raw,保留决策要点。"""
    return {
        "code": r["code"], "name": r["name"], "total": r["total"],
        "decision": r["decision"], "action": r["action"], "gate": r["gate"],
        "contrib": r["contrib"],
        "scores": {k: v.get("score") for k, v in r["layers"].items()},
        "veto": r["veto"]["reasons"], "warnings": r["veto"]["warnings"],
    }


def main():
    args = parse_args()
    set_verbose(not args.quiet)

    codes = list(args.codes)
    if args.watchlist:
        with open(args.watchlist) as f:
            codes += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    codes = [normalize_code(c) for c in codes]
    if not codes:
        print("用法:python screen.py <代码> [代码...]   例:python screen.py 600519")
        sys.exit(1)

    # 市场环境只算一次,批量复用
    mkt = market.evaluate()
    results = [scoring.evaluate_stock(c, policy_adjust=args.policy, market_ctx=mkt)
               for c in codes]

    if args.json:
        print(json.dumps([_strip_for_json(r) for r in results],
                         ensure_ascii=False, indent=2))
        return

    if len(results) == 1:
        print(report.render(results[0]))
        return

    # 批量:逐只详情 + 排名汇总
    for r in results:
        print(report.render(r))
        print()
    ranked = sorted(results, key=lambda x: (x["total"] is not None, x["total"] or -1),
                    reverse=True)
    print("═" * 60)
    print(" 排名汇总(按总分)")
    print("═" * 60)
    for i, r in enumerate(ranked, 1):
        print(f" {i:>2}. {r['code']} {r.get('name') or '':<8} "
              f"{str(r['total']):>5}  {r['decision']:<8} {r['action']}")


if __name__ == "__main__":
    main()
