"""backtest_ind.py - בדיקת עבר לאינדיקטורים טכניים ולמסחר יומי, מול הבוט הנוכחי.

חלק א (נרות יומיים, 5 שנים, כל S&P 500): ממוצעים נעים, MACD, בולינגר, סטוכסטיק,
נרות יפניים (בולע, פטיש), גאפים, פריצות (טורטלס) ומחזורי מסחר חריגים.
חלק ב (מסחר יומי - נכנסים ויוצאים באותו יום): פריצת טווח הפתיחה, חזרה ל-VWAP, גאפים.
  נרות 5 דקות: רק 60 ימי המסחר האחרונים (המגבלה של הנתונים החינמיים).
  נרות שעה: שנתיים אחורה.

אותם כללי הגינות כמו ב-backtest.py: איתות על נר סגור, ביצוע רק מהנר הבא,
עמלה + החלקה (BT_COST) ועמלת ברוקר לכל פקודה (BT_FEE), תיק $10,000 עם 6 או 10 מקומות.
"""
import os
import json
import time
from datetime import datetime, timezone

os.environ.setdefault("BT_UNIVERSE", "sp500")
os.environ.setdefault("BT_YEARS", "5")
import numpy as np
import pandas as pd
import yfinance as yf
import backtest as B
import rsi2lib as R2

OUT_FILE = "backtest_results_ind.json"
WARM = B.WARM


# ---------- אינדיקטורים ----------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def cross_up(a, b):
    return (a > b) & (a.shift() <= b.shift())


def cross_dn(a, b):
    return (a < b) & (a.shift() >= b.shift())


def run_daily(d, tk, sig, prio, stop_atr=None, target_atr=None, trail=False, exit_cond=None, max_hold=20):
    """מנוע כללי: איתות בסגירת יום i, קנייה בפתיחה של i+1.
    יציאה: סטופ/יעד לפי ATR (נבדק תוך כדי יום, סטופ קודם - שמרני), או תנאי יציאה בסגירה -> מכירה בפתיחה הבאה,
    או מכירה בסגירה אחרי max_hold ימים."""
    O, H, Lo, C = (d[k].values for k in ("Open", "High", "Low", "Close"))
    A = B.atr(d).values
    S = sig.fillna(False).values.astype(bool)
    X = exit_cond.fillna(False).values.astype(bool) if exit_cond is not None else None
    P = prio.values
    n, i, out = len(d), WARM, []
    while i < n - 1:
        if not S[i] or np.isnan(A[i]):
            i += 1
            continue
        fi = i + 1
        px = O[fi]
        if not px or px <= 0:
            i += 1
            continue
        stop = px - stop_atr * A[i] if stop_atr else -1.0
        target = px + target_atr * A[i] if target_atr else None
        j, done = fi, None
        while j < n:
            if Lo[j] <= stop:
                done = B.trade(tk, d.index[fi], px, d.index[j], min(O[j], stop), "סטופ", j - fi)
                break
            if target is not None and H[j] >= target:
                done = B.trade(tk, d.index[fi], px, d.index[j], max(O[j], target), "יעד", j - fi)
                break
            if X is not None and X[j] and j + 1 < n:
                done = B.trade(tk, d.index[fi], px, d.index[j + 1], O[j + 1], "תנאי יציאה", j + 1 - fi)
                j += 1
                break
            if j - fi + 1 >= max_hold:
                done = B.trade(tk, d.index[fi], px, d.index[j], C[j], "זמן", j - fi)
                break
            if trail and stop_atr and not np.isnan(A[j]):
                stop = max(stop, C[j] - stop_atr * A[j])
            j += 1
        if done:
            done["prio"] = float(P[i]) if not np.isnan(P[i]) else 0.0
            out.append(done)
        i = j + 1
    return out


def daily_strategies(d, tk, prio):
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    s5, s20, s50, s200 = (c.rolling(n).mean() for n in (5, 20, 50, 200))
    e20, e50 = ema(c, 20), ema(c, 50)
    up = c > s200
    va = v.rolling(20).mean()
    out = {}
    # ממוצעים נעים
    out["ma_cross"] = run_daily(d, tk, cross_up(e20, e50) & up, prio, stop_atr=3, exit_cond=cross_dn(e20, e50), max_hold=60)
    out["golden"] = run_daily(d, tk, cross_up(s50, s200), prio, exit_cond=cross_dn(s50, s200), max_hold=250)
    # MACD
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    out["macd"] = run_daily(d, tk, cross_up(macd, sig) & (macd < 0) & up, prio, stop_atr=3, exit_cond=cross_dn(macd, sig), max_hold=30)
    # בולינגר
    sd = c.rolling(20).std()
    out["bb"] = run_daily(d, tk, (c < s20 - 2 * sd) & up, prio, exit_cond=c > s20, max_hold=10)
    # סטוכסטיק
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    dd = k.rolling(3).mean()
    out["stoch"] = run_daily(d, tk, cross_up(k, dd) & (k < 20) & up, prio, exit_cond=k > 80, max_hold=10)
    # נרות יפניים
    body = (c - o).abs()
    down3 = (c < c.shift()) & (c.shift() < c.shift(2)) & (c.shift(2) < c.shift(3))
    engulf = (c > o) & (c.shift() < o.shift()) & (c >= o.shift()) & (o <= c.shift()) & down3.shift().fillna(False).astype(bool)
    out["engulf"] = run_daily(d, tk, engulf & up, prio, stop_atr=1.5, target_atr=2, max_hold=10)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    hammer = (lower >= 2 * body) & (upper <= body) & (body > 0) & (l <= l.rolling(10).min())
    out["hammer"] = run_daily(d, tk, hammer & up, prio, stop_atr=1.5, target_atr=2, max_hold=10)
    # גאפים
    gap = o / c.shift() - 1
    out["gap_dn_rev"] = run_daily(d, tk, (gap < -0.02) & (c > o) & up, prio, exit_cond=c > s5, max_hold=5)
    out["gap_up_go"] = run_daily(d, tk, (gap > 0.03) & (v > 2 * va) & ((c - l) > 0.75 * (h - l)), prio,
                                 stop_atr=2, trail=True, max_hold=20)
    # פריצות ומחזורי מסחר
    out["donchian"] = run_daily(d, tk, c > h.rolling(55).max().shift(), prio, exit_cond=c < l.rolling(20).min().shift(), max_hold=250)
    out["vol_spike"] = run_daily(d, tk, (v > 3 * va) & (c / c.shift() - 1 > 0.03) & (c > s50), prio,
                                 stop_atr=2, trail=True, max_hold=20)
    return out


# ---------- מסחר יומי ----------
def dl_intra(tks, interval, period):
    out = {}
    for i in range(0, len(tks), 50):
        part = tks[i:i + 50]
        df = None
        for attempt in range(3):
            try:
                df = yf.download(part, period=period, interval=interval, auto_adjust=False, prepost=False,
                                 group_by="ticker", progress=False, threads=True)
                break
            except Exception as ex:
                print(f"[intra {interval}] {ex}", flush=True)
                time.sleep(10 * (attempt + 1))
        if df is None or df.empty:
            continue
        for t in part:
            try:
                x = (df[t] if len(part) > 1 else df).dropna(subset=["Open", "High", "Low", "Close"])
                if len(x) > 50:
                    if x.index.tz is not None:
                        x = x.tz_convert("America/New_York")
                    out[t] = x
            except Exception:
                pass
        print(f"[intra {interval}] {min(i + 50, len(tks))}/{len(tks)}", flush=True)
    return out


def intraday_trades(tk, x, k_open, kind):
    """kind: orb / orb_rvol / vwap / gapgo / gapfill. k_open = כמה נרות הם 'טווח הפתיחה'."""
    O, H, Lo, C, V = (x[c].values.astype(float) for c in ("Open", "High", "Low", "Close", "Volume"))
    days = x.index.normalize()
    bounds = np.flatnonzero(np.r_[True, days[1:] != days[:-1], True])
    out, prev_close, first_vols = [], None, []
    for a, b in zip(bounds[:-1], bounds[1:]):
        n = b - a
        day = pd.Timestamp(days[a].date())
        if n < k_open + 2:
            prev_close = C[b - 1]
            continue
        fv = V[a:a + k_open].sum()
        rvol = fv / np.mean(first_vols[-14:]) if len(first_vols) >= 5 and np.mean(first_vols[-14:]) > 0 else None
        first_vols.append(fv)
        pc = prev_close
        prev_close = C[b - 1]
        if pc is None or O[a] < 5:
            continue
        gap = O[a] / pc - 1
        tr = None

        def run(entry_k, px, stop, target=None, vwap=None):
            for j in range(entry_k, b):
                if Lo[j] <= stop:
                    return min(O[j], stop), "סטופ"
                tg = vwap[j - a - 1] if vwap is not None else target  # VWAP של הנר הקודם (בלי הצצה)
                if tg is not None and H[j] >= tg:
                    return max(O[j], tg), "יעד"
            return C[b - 1], "סוף היום"

        if kind in ("orb", "orb_rvol"):
            if kind == "orb_rvol" and (rvol is None or rvol < 2):
                continue
            rh, rl = H[a:a + k_open].max(), Lo[a:a + k_open].min()
            for j in range(a + k_open, b - 1):
                if C[j] > rh:
                    px = O[j + 1]
                    if px > rl:
                        ex, why = run(j + 1, px, rl)
                        tr = (px, ex, why)
                    break
        elif kind == "vwap":
            tp = (H[a:b] + Lo[a:b] + C[a:b]) / 3
            cv = np.cumsum(V[a:b])
            vw = np.where(cv > 0, np.cumsum(tp * V[a:b]) / np.where(cv > 0, cv, 1), C[a:b])
            for j in range(a + k_open * 2, b - 7):
                if C[j] < vw[j - a] * 0.985:
                    px = O[j + 1]
                    ex, why = run(j + 1, px, px * 0.99, vwap=vw)
                    tr = (px, ex, why)
                    break
        elif kind == "gapgo":
            if gap > 0.03 and C[a] > O[a] and (rvol is None or rvol >= 1.5):
                px = O[a + 1]
                if px > Lo[a]:
                    ex, why = run(a + 1, px, Lo[a])
                    tr = (px, ex, why)
        elif kind == "gapfill":
            if -0.06 < gap < -0.02 and C[a] > O[a]:
                px = O[a + 1]
                if Lo[a] < px < pc:
                    ex, why = run(a + 1, px, Lo[a], target=pc)
                    tr = (px, ex, why)
        if tr:
            t = B.trade(tk, day, tr[0], day, tr[1], tr[2], 0)
            t["prio"] = float(rvol) if rvol else float(abs(gap))
            out.append(t)
    return out


def intra_sim(trades, start_date, end_date, slots, frac, capital=10000.0):
    """תיק למסחר יומי: כל יום עד `slots` עסקאות (החזקות ביותר קודם), כל אחת `frac` מהשווי, הכל נסגר באותו יום."""
    days = pd.bdate_range(start_date, end_date)
    by = {}
    for t in trades:
        by.setdefault(t["in"], []).append(t)
    eq, curve, taken = capital, [], []
    for d in days:
        today = sorted(by.get(str(d.date()), []), key=lambda x: -x.get("prio", 0))[:slots]
        base = eq
        for t in today:
            eq += base * frac * t["pct"] / 100 - 2 * B.FEE * (capital / 10000.0)
            taken.append(t)
        eq = max(eq, 0.0)  # תיק לא יורד מתחת לאפס
        curve.append(eq)
    e = np.array(curve or [capital])
    yrs = max(len(e) / 252, 0.1)
    p = np.array([t["pct"] for t in taken]) if taken else np.array([0.0])
    w, l = (p > 0).sum(), (p < 0).sum()
    peak = np.maximum.accumulate(e)
    return {"final": round(float(e[-1]), 0), "ret": round(float(e[-1] / capital - 1) * 100, 1),
            "cagr": round(float(max(e[-1] / capital, 1e-9) ** (1 / yrs) - 1) * 100, 1),
            "dd": round(float(((e - peak) / peak).min() * 100), 1), "taken": len(taken),
            "win_rate": round(w / max(1, w + l) * 100, 1)}


NAMES = {
    "top30_nostop": ("הבוט היום (להשוואה)", "תיקון במגמה: RSI2<10, 30% החזקות, בלי פער למעלה, בלי סטופ. 5 שנים"),
    "ma_cross": ("ממוצעים נעים: EMA 20 חוצה את EMA 50", "קנייה כשהממוצע הקצר חוצה למעלה את הארוך (מעל ממוצע 200), יציאה בחצייה למטה. סטופ 3 ATR"),
    "golden": ("צלב הזהב: ממוצע 50 חוצה את ממוצע 200", "קנייה בצלב הזהב, מכירה בצלב המוות. עסקאות ארוכות"),
    "macd": ("MACD חוצה את קו האות מתחת לאפס", "רק במניה מעל ממוצע 200. יציאה כש-MACD חוצה למטה. סטופ 3 ATR"),
    "bb": ("בולינגר: סגירה מתחת לרצועה התחתונה", "רק מעל ממוצע 200. יציאה כשחוזרת מעל ממוצע 20 או אחרי 10 ימים"),
    "stoch": ("סטוכסטיק: חצייה למעלה מתחת ל-20", "רק מעל ממוצע 200. יציאה כשהסטוכסטיק מעל 80 או אחרי 10 ימים"),
    "engulf": ("נר יפני: בולע עולה (Bullish Engulfing)", "אחרי 3 ימי ירידה, במגמת עלייה. יעד 2 ATR, סטופ 1.5 ATR, עד 10 ימים"),
    "hammer": ("נר יפני: פטיש (Hammer) בשפל של 10 ימים", "במגמת עלייה. יעד 2 ATR, סטופ 1.5 ATR, עד 10 ימים"),
    "gap_dn_rev": ("גאפ למטה שהתהפך", "נפתחה 2% מתחת לסגירה וסגרה מעל הפתיחה, במגמת עלייה. יציאה מעל ממוצע 5 או אחרי 5 ימים"),
    "gap_up_go": ("גאפ למעלה עם מחזור גבוה", "נפתחה 3%+ למעלה, מחזור כפול מהרגיל, סגרה ליד השיא. סטופ נגרר 2 ATR, עד 20 ימים"),
    "donchian": ("פריצת שיא 55 יום (שיטת הצבים)", "קנייה בסגירה מעל שיא 55 יום, מכירה מתחת לשפל 20 יום"),
    "vol_spike": ("מחזור מסחר חריג", "מחזור פי 3 מהממוצע ועלייה של 3%+ מעל ממוצע 50. סטופ נגרר 2 ATR, עד 20 ימים"),
    "orb30": ("יומי: פריצת טווח 30 הדקות הראשונות", "נרות 5 דק', 60 ימים אחרונים. קנייה בפריצת השיא, סטופ בשפל הטווח, מכירה בסוף היום"),
    "orb30_rvol": ("יומי: פריצת 30 דק' + מחזור כפול", "כמו הקודם, רק במניות עם מחזור פתיחה פי 2 מהרגיל (Stocks in play). 60 ימים"),
    "vwap": ("יומי: חזרה ל-VWAP", "נרות 5 דק', 60 ימים. אחרי 10:30, מניה 1.5% מתחת ל-VWAP: יעד VWAP, סטופ 1%, מכירה בסוף היום"),
    "gapgo5": ("יומי: גאפ למעלה וממשיכה", "נרות 5 דק', 60 ימים. גאפ 3%+ ונר ראשון ירוק: קנייה, סטופ בשפל הנר הראשון, מכירה בסוף היום"),
    "gapfill5": ("יומי: סגירת גאפ למטה", "נרות 5 דק', 60 ימים. גאפ 2-6% למטה ונר ראשון ירוק: יעד הסגירה של אתמול"),
    "orb60h": ("יומי: פריצת השעה הראשונה", "נרות שעה, שנתיים. קנייה בפריצת שיא השעה הראשונה, סטופ בשפל שלה, מכירה בסוף היום"),
    "orb60h_rvol": ("יומי: פריצת השעה הראשונה + מחזור כפול", "כמו הקודם, רק במניות עם מחזור שעה ראשונה פי 2 מהרגיל. שנתיים"),
    "gapgo1h": ("יומי: גאפ למעלה וממשיכה (שנתיים)", "נרות שעה, שנתיים. גאפ 3%+ ושעה ראשונה ירוקה: קנייה, סטופ בשפל השעה הראשונה"),
}


def main():
    t0 = time.time()
    tks = B.tickers()
    data = B.download(tks)
    tks = [t for t in tks if t in data]
    spy = data["SPY"]["Close"]
    start_date = str(spy.index[-1].date().replace(year=spy.index[-1].year - B.YEARS))
    ENR = {t: R2.enrich(data[t], spy) for t in tks}
    RANK = pd.DataFrame({t: ENR[t]["ret"] for t in tks}).rank(axis=1, pct=True)  # בדיוק כמו בבוט
    S, PERIOD = {k: [] for k in NAMES}, {}
    for n, t in enumerate(tks, 1):
        if n % 50 == 0:
            print(f"[daily {n}/{len(tks)}]", flush=True)
        try:
            d = data[t]
            pr = RANK[t].reindex(d.index)
            for k, v in daily_strategies(d, t, pr).items():
                S[k] += v
            S["top30_nostop"] += B.strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], gap_up=0.03, no_stop=True)
        except Exception as ex:
            print(f"  skip {t}: {ex}", flush=True)
    # מסחר יומי
    for interval, period, specs in (("5m", "60d", (("orb30", 6, "orb"), ("orb30_rvol", 6, "orb_rvol"), ("vwap", 6, "vwap"),
                                                   ("gapgo5", 1, "gapgo"), ("gapfill5", 1, "gapfill"))),
                                    ("1h", "730d", (("orb60h", 1, "orb"), ("orb60h_rvol", 1, "orb_rvol"), ("gapgo1h", 1, "gapgo")))):
        try:
            intra = dl_intra(tks, interval, period)
            first = min((x.index[0] for x in intra.values()), default=None)
            for key, k_open, kind in specs:
                for t, x in intra.items():
                    try:
                        S[key] += intraday_trades(t, x, k_open, kind)
                    except Exception as ex:
                        print(f"  {key} {t}: {ex}", flush=True)
                if first is not None:
                    PERIOD[key] = str(first.date())
            del intra
        except Exception as ex:
            print(f"[intraday {interval}] {ex}", flush=True)
    for k in S:
        for tr in S[k]:
            tr["pct"] = round(tr["pct"] - B.COST, 3)
    BH = B.buy_hold(data, tks, start_date)
    sp = spy[spy.index >= start_date]
    strategies = []
    for k, v in S.items():
        if not v:
            continue
        sd = PERIOD.get(k, start_date)
        try:
            if k in PERIOD:  # מסחר יומי: הכל נסגר באותו יום
                ed = str(spy.index[-1].date())
                port = {"p6": intra_sim(v, sd, ed, 6, 1 / 6), "p10": intra_sim(v, sd, ed, 10, 0.10)}
                if pd.Timestamp(ed) - pd.Timestamp(sd) < pd.Timedelta(days=200):  # 60 ימים: אין משמעות לתשואה שנתית
                    for q in port.values():
                        q["cagr"] = None
            else:
                port = {"p6": B.portfolio_sim(v, data, sd, 6, 1 / 6), "p10": B.portfolio_sim(v, data, sd, 10, 0.10)}
        except Exception as ex:
            print(f"[portfolio] {k}: {ex}", flush=True)
            port = {}
        desc = NAMES[k][1] + (f" · נבדק מ-{sd}" if k in PERIOD else "")
        strategies.append({"key": k, "name": NAMES[k][0], "desc": desc, **B.stats(v, sd), **port})
    out = {"updatedAt": datetime.now(timezone.utc).strftime("%d/%m %H:%M UTC"), "years": B.YEARS, "from": start_date,
           "to": str(spy.index[-1].date()), "tickers": len(tks),
           "spy_return": round(float(sp.iloc[-1] / sp.iloc[0] - 1) * 100, 1),
           "spy_cagr": round(float((sp.iloc[-1] / sp.iloc[0]) ** (252 / max(len(sp), 1)) - 1) * 100, 1),
           "spy_dd": round(float(((sp - sp.cummax()) / sp.cummax()).min() * 100), 1),
           "universe": "ind", "buy_hold": BH, "runtime_sec": round(time.time() - t0), "cost": B.COST,
           "notes": ["אינדיקטורים: נרות יומיים, איתות בסגירה, ביצוע מהיום הבא",
                     "מסחר יומי: איתות על נר סגור, ביצוע בנר הבא, כל עסקה נסגרת עד סוף אותו יום",
                     "נרות 5 דקות קיימים רק ל-60 הימים האחרונים: תשואה שנתית מהם היא הערכה גסה בלבד",
                     f"עמלה + החלקה: {B.COST}% מכל עסקה", f"עמלת ברוקר ${B.FEE:g} לכל פקודה",
                     "תיק $10,000: עד 6 או 10 עסקאות במקביל, החזקות ביותר קודם",
                     "רשימת S&P 500 של היום: מניות שנפלו מהמדד בדרך לא נכללות"],
           "strategies": strategies}
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({s["key"]: {k: s.get(k) for k in ("trades", "win_rate", "expectancy")} | {"p6": s.get("p6")}
                      for s in out["strategies"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
