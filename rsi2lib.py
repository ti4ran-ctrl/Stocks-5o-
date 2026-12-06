"""rsi2lib.py - אסטרטגיית "תיקון במגמה" (RSI 2). משותף לבוט (run_scanner.py) ולבודק ההיסטורי (backtest.py),
כך שהבוט סוחר בדיוק לפי הכללים שנבדקו.

כניסה (על נר יומי סגור): מחיר מעל ממוצע 200 + RSI של יומיים מתחת ל-10 (+ סינון חוזק יחסי לפי ההגדרה).
ביצוע: בפתיחה של יום המסחר הבא.
יציאה: סגירה מעל ממוצע 5 -> מכירה בפתיחה הבאה; או אחרי 10 ימי מסחר; סטופ = 3 ATR מתחת למחיר הקנייה.
"""
import numpy as np
import pandas as pd

ATR_STOP = 3.0
MAX_HOLD = 10
RSI_MAX = 10
RS_LOOKBACK = 126  # כחצי שנה


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(d, n=14):
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def enrich(d, spy_close):
    c = d["Close"]
    out = pd.DataFrame(index=d.index)
    out["close"] = c
    out["s200"] = c.rolling(200).mean()
    out["s5"] = c.rolling(5).mean()
    out["r2"] = rsi(c, 2)
    out["atr"] = atr(d)
    out["ret"] = c.pct_change(RS_LOOKBACK)
    spy = spy_close.reindex(d.index).ffill()
    out["rs"] = out["ret"] - spy.pct_change(RS_LOOKBACK)  # חוזק מול S&P 500
    return out


def entry_signal(close, s200, r2, rs=None, rank_pct=None, mode="none"):
    """mode: none = בלי סינון חוזק | spy = רק מניות שחזקות מ-S&P 500 | top30 = רק 30% החזקות ברשימה"""
    if not (close > s200 and r2 < RSI_MAX):
        return False
    if mode == "spy":
        return rs is not None and not np.isnan(rs) and rs > 0
    if mode == "top30":
        return rank_pct is not None and not np.isnan(rank_pct) and rank_pct >= 0.7
    return True


def exit_signal(close, s5, days_held):
    return close > s5 or days_held >= MAX_HOLD


def buy_below_price(close_series, n=2, level=RSI_MAX):
    """מחיר הסגירה הבא שמתחתיו RSI(2) יירד מתחת ל-10 (כלומר תיווצר ירידה חדה מספיק).
    מחושב מאותה נוסחת RSI שהבוט משתמש בה (ממוצע אקספוננציאלי, alpha=1/n)."""
    c = close_series.dropna()
    if len(c) < n + 2:
        return np.nan
    d = c.diff()
    a = 1 / n
    up = float(d.clip(lower=0).ewm(alpha=a, adjust=False).mean().iloc[-1])
    dn = float((-d.clip(upper=0)).ewm(alpha=a, adjust=False).mean().iloc[-1])
    k = level / (100 - level)  # RSI<level  <=>  up'/dn' < k
    # ירידה של x: up' = up*(1-a), dn' = dn*(1-a) + a*x  ->  נדרש dn' > up'/k
    need = ((up * (1 - a)) / k - dn * (1 - a)) / a
    return float(c.iloc[-1] - max(0.0, need))


def snapshot(t, e, close_series, rank_pct, mode, live=None):
    """מצב מניה לפי כללי הבוט - לסורק, לבדיקה הידנית ולמעקב."""
    last = e.iloc[-1]
    close, s200, s5, r2, at, rs = (float(last[k]) for k in ("close", "s200", "s5", "r2", "atr", "rs"))
    price = float(live) if live else close
    above = close > s200
    strong = (rs > 0) if mode == "spy" else (rank_pct is not None and rank_pct >= 0.7) if mode == "top30" else True
    signal = entry_signal(close, s200, r2, rs, rank_pct, mode)
    bb = buy_below_price(close_series)
    bb_ok = not np.isnan(bb) and bb > s200
    dist = (bb / price - 1) * 100 if bb_ok else None
    if signal:
        status, code = "איתות קנייה", "signal"
    elif not above:
        status, code = "מתחת לממוצע 200", "trend"
    elif not strong:
        status, code = "לא מספיק חזקה", "weak"
    elif dist is not None and dist >= -3:
        status, code = "קרובה לאיתות", "near"
    else:
        status, code = "במעקב - עוד לא", "wait"
    f = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)
    return {"ticker": t, "price": f(price), "close": f(close), "chgPct": f((price / close - 1) * 100),
            "s200": f(s200), "above200": bool(above), "s5": f(s5), "rsi2": f(r2),
            "rankPct": f(rank_pct * 100) if rank_pct is not None and not np.isnan(rank_pct) else None,
            "rsPct": f(rs * 100), "strong": bool(strong), "signal": bool(signal),
            "buyBelow": f(bb) if bb_ok else None, "distPct": f(dist), "exitAbove": f(s5),
            "stop": f(price - ATR_STOP * at), "stopPct": f(-ATR_STOP * at / price * 100),
            "exitPct": f((s5 / price - 1) * 100), "status": status, "code": code,
            "day": str(e.index[-1].date())}
