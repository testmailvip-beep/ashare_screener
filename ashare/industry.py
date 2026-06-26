"""第1层:行业景气 + 政策。
完全自动化不现实(政策/国际形势需人判断),故采用:
  自动部分 = 行业板块动量 + 个股相对大盘强弱;
  人工部分 = policy_adjust(-20~+20),反映政策/国际形势顺逆风。"""
from __future__ import annotations

import config
from ashare import datasource as ds
from ashare.utils import to_float, clamp


def _ret(vals, n):
    vals = [v for v in vals if v is not None]
    if len(vals) <= n:
        return None
    return vals[-1] / vals[-1 - n] - 1


def evaluate(code: str, policy_adjust: float = 0.0):
    raw, notes = {}, []
    subs = {}

    # 个股相对沪深300 的 60 日强弱(相对强弱 RS)
    # 个股与指数用 days=400,命中 market/timing 同一缓存(省请求、减失败);
    # 行业板块线(下方 board_industry_hist)用其默认天数,_ret(20) 够用即可
    sh = ds.stock_hist(code, days=400)
    idx = ds.index_hist(config.INDEX_SYMBOL, days=400)
    if sh is not None and idx is not None and "收盘" in sh.columns and "收盘" in idx.columns:
        s = [to_float(x) for x in sh["收盘"].tolist()]
        i = [to_float(x) for x in idx["收盘"].tolist()]
        rs60 = (_ret(s, 60) or 0) - (_ret(i, 60) or 0)
        raw["相对大盘60日%"] = round(rs60 * 100, 1)
        subs["相对强弱"] = clamp(60 + rs60 * 100 * 2)  # 跑赢大盘加分
        if rs60 < -0.1:
            notes.append("⚠ 个股明显跑输大盘,资金不认可")

    # 行业板块动量(尽力而为:个股所属行业)
    info = ds.individual_info(code)
    board = None
    if info is not None:
        try:
            kv = dict(zip(info.iloc[:, 0], info.iloc[:, 1]))
            board = kv.get("行业")
            raw["所属行业"] = board
        except Exception:
            pass
    if board:
        bh = ds.board_industry_hist(board)
        if bh is not None and "收盘" in bh.columns:
            b = [to_float(x) for x in bh["收盘"].tolist()]
            r20 = _ret(b, 20)
            raw["行业20日%"] = round(r20 * 100, 1) if r20 is not None else None
            if r20 is not None:
                subs["行业动量"] = clamp(55 + r20 * 100 * 3)

    # 人工政策/国际形势修正
    if policy_adjust:
        notes.append(f"人工政策修正:{policy_adjust:+.0f}")

    valid = {k: v for k, v in subs.items() if v is not None}
    # 与其它层口径一致:无任何自动数据且无人工修正时,返回 None -> 聚合时不计权,
    # 不再硬塞中性 50 把总分往中间拽。
    if not valid and not policy_adjust:
        return {"score": None, "subs": {}, "raw": raw,
                "notes": ["· 行业/相对强弱数据缺失,本层不计权"],
                "policy_adjust": 0.0, "missing": True}
    base = sum(valid.values()) / len(valid) if valid else 50.0
    score = clamp(base + policy_adjust)
    return {
        "score": round(score, 1),
        "subs": valid,
        "raw": raw,
        "notes": notes or (["· 行业数据有限,以相对强弱为主"] if valid else
                           ["· 仅人工政策修正,无自动数据"]),
        "policy_adjust": policy_adjust,
        "missing": not valid,
    }
