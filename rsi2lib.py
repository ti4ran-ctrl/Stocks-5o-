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
