"""第4层:资金面 + 技术面择时。决定"哪个点位进"。
趋势(均线多头)+ 量价(放量突破/缩量回踩)+ 北向个股流向。"""
from __future__ import annotations

import config
from ashare import datasource as ds
from ashare.utils import to_float

T = config.TIMING


def _ma(vals, n):
    return sum(vals[-n:]) / n if len(vals) >= n else None


def evaluate(code: str):
    df = ds.stock_hist(code, days=400, adjust="qfq")
    subs, raw, notes = {}, {}, []

    if df is None or "收盘" not in df.columns:
        return {"score": None, "subs": {}, "raw": {}, "notes": ["· 个股行情缺失"],
                "missing": True}

    close = [to_float(x) for x in df["收盘"].tolist()]
    close = [x for x in close if x is not None]
    vol = [to_float(x) for x in df["成交量"].tolist()] if "成交量" in df.columns else []
    last = close[-1]
    ma_s = _ma(close, T["ma_short"])
    ma_l = _ma(close, T["ma_long"])
    ma_l_prev = _ma(close[:-10], T["ma_long"]) if len(close) > T["ma_long"] + 10 else None

    raw["现价"] = round(last, 2)
    raw[f"MA{T['ma_short']}"] = round(ma_s, 2) if ma_s else None
    raw[f"MA{T['ma_long']}"] = round(ma_l, 2) if ma_l else None

    # 1 趋势:多头排列(价 > 短均 > 长均,且长均向上)
    if ma_s and ma_l:
        bull_stack = last > ma_s > ma_l and (ma_l_prev is None or ma_l > ma_l_prev)
        subs["趋势"] = 100.0 if bull_stack else (
            60.0 if last > ma_l else 25.0)
        if not bull_stack and last < ma_l:
            notes.append("⚠ 价在MA60下方,趋势偏弱,不宜追")

    # 2 量价:近5日是否放量突破 / 健康缩量
    if vol and len(vol) > T["vol_ma"]:
        v_now = sum(vol[-3:]) / 3
        v_ma = _ma(vol, T["vol_ma"])
        ratio = v_now / v_ma if v_ma else None
        raw["量比(3日/20日)"] = round(ratio, 2) if ratio else None
        # 价创20日新高 + 放量 = 突破
        high20 = max(close[-20:])
        breakout = last >= high20 * 0.99 and ratio and ratio >= T["breakout_vol_ratio"]
        if breakout:
            subs["量价"] = 95.0
            notes.append("✓ 放量突破20日新高,进场信号")
        elif ratio and ratio < 0.8 and ma_s and last > ma_s:
            subs["量价"] = 75.0  # 缩量回踩均线上方,健康
        else:
            subs["量价"] = 55.0

    # 3 距MA20乖离:回踩均线附近进场更优(不追高)
    if ma_s:
        dev = (last - ma_s) / ma_s
        raw["乖离MA20%"] = round(dev * 100, 1)
        if -0.03 <= dev <= 0.05:
            subs["进场点位"] = 90.0      # 贴近均线,性价比高
        elif dev > 0.15:
            subs["进场点位"] = 35.0      # 已大幅偏离,追高风险
            notes.append("⚠ 偏离MA20较远,追高风险")
        else:
            subs["进场点位"] = 65.0

    # 4 北向个股净流向(有则加权)
    nb = ds.northbound_individual(code)
    if nb is not None:
        for col in nb.columns:
            if "持股市值" in col or "持股数" in col:
                vals = [to_float(x) for x in nb[col].tolist() if to_float(x) is not None]
                if len(vals) >= 6:
                    trend_up = vals[-1] > vals[-6]
                    subs["北向个股"] = 80.0 if trend_up else 40.0
                    break

    valid = {k: v for k, v in subs.items() if v is not None}
    score = sum(valid.values()) / len(valid) if valid else None
    return {
        "score": round(score, 1) if score is not None else None,
        "subs": valid,
        "raw": raw,
        "notes": notes,
        "missing": score is None,
    }
