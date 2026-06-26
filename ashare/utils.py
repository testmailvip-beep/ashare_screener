"""通用工具:日志、缓存、安全取数、数字解析。"""
from __future__ import annotations
import os
import time
import pickle
import hashlib
import functools
from datetime import datetime

import config

# ───────────────────────── 日志 ─────────────────────────
_VERBOSE = True


def set_verbose(v: bool):
    global _VERBOSE
    _VERBOSE = v


def log(msg: str):
    if _VERBOSE:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ───────────────────────── 数字解析 ─────────────────────────
def to_float(x, default=None):
    """把 akshare 各种格式('1.2亿' / '--' / '12.3%' / None)转成 float。"""
    if x is None:
        return default
    if isinstance(x, (int, float)):
        try:
            f = float(x)
            return default if (f != f) else f  # 过滤 NaN
        except Exception:
            return default
    s = str(x).strip().replace(",", "").replace("%", "")
    if s in ("", "--", "-", "None", "nan", "NaN"):
        return default
    mult = 1.0
    if s.endswith("万亿"):
        mult, s = 1e12, s[:-2]
    elif s.endswith("亿"):
        mult, s = 1e8, s[:-1]
    elif s.endswith("万"):
        mult, s = 1e4, s[:-1]
    try:
        return float(s) * mult
    except Exception:
        return default


def pct_rank(series, value):
    """value 在历史 series 中的分位(0~1),越小越便宜/越低。"""
    vals = [v for v in series if v is not None and v == v]
    if not vals or value is None:
        return None
    below = sum(1 for v in vals if v <= value)
    return below / len(vals)


def clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


# ───────────────────────── 缓存 ─────────────────────────
def _cache_path(key: str) -> str:
    d = os.path.expanduser(config.CACHE_DIR)
    os.makedirs(d, exist_ok=True)
    h = hashlib.md5(key.encode()).hexdigest()
    return os.path.join(d, f"{h}.pkl")


def disk_cache(ttl: int = config.CACHE_TTL_S):
    """按参数缓存返回值到磁盘,降低对数据源的请求频率。"""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = f"{fn.__name__}:{args}:{sorted(kwargs.items())}"
            path = _cache_path(key)
            if os.path.exists(path) and (time.time() - os.path.getmtime(path)) < ttl:
                try:
                    with open(path, "rb") as f:
                        return pickle.load(f)
                except Exception:
                    pass
            result = fn(*args, **kwargs)
            if result is not None:
                try:
                    with open(path, "wb") as f:
                        pickle.dump(result, f)
                except Exception:
                    pass
            return result
        return wrapper
    return deco


# ───────────────────────── 代码格式 ─────────────────────────
def normalize_code(code: str) -> str:
    """统一成 6 位数字代码。'sh600519'/'600519.SH' -> '600519'。"""
    s = "".join(ch for ch in str(code) if ch.isdigit())
    return s.zfill(6)[-6:]


def to_em_symbol(code: str) -> str:
    """转东方财富财报接口要的 'SH600519' / 'SZ000001' / 'BJ430047'。"""
    c = normalize_code(code)
    if c.startswith(("60", "68", "90", "11", "51")):
        return "SH" + c
    if c.startswith(("00", "30", "12", "20", "15")):
        return "SZ" + c
    if c.startswith(("43", "83", "87", "88", "92")):
        return "BJ" + c
    return "SH" + c


class DataMissing(Exception):
    """数据源不可用 / 拉取失败。上层据此降级而非崩溃。"""
