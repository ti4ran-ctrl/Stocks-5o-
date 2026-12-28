"""backtest_earn.py - בדיקת עבר למסחר לפי דוחות חברה (הסחף אחרי דוח / PEAD), לבד ובשילוב עם הבוט.

הרעיון (נחקר מאז 1968, Ball & Brown): מניה שמפרסמת רווח גבוה מהציפיות ממשיכה לעלות עוד שבועות,
כי השוק מעכל את החדשות לאט.
כללי הוגנות: נכנסים רק בפתיחה שאחרי יום התגובה לדוח (אחרי שהדוח והתגובה כבר ידועים),
עמלה + החלקה ועמלת ברוקר כמו בשאר הבדיקות, תיק $10,000 עם 6 או 10 מקומות.
היסטוריית הדוחות מ-Yahoo (חינמית) - בערך 3-5 שנים אחורה.
"""
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

os.environ.setdefault("BT_UNIVERSE", "sp500")
os.environ.setdefault("BT_YEARS", "5")
import numpy as np
import pandas as pd
import yfinance as yf
import backtest as B
import rsi2lib as R2

OUT_FILE = "backtest_results_earn.json"
CACHE = "earnings_history.json"


def fetch_one(t):
    for attempt in range(3):
        try:
            df = yf.Ticker(t).get_earnings_dates(limit=28)
            if df is None or df.empty:
                return t, []
            out = []
            for ts, r in df.iterrows():
                ts = pd.Timestamp(ts)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert("America/New_York")
                est, rep, sur = r.get("EPS Estimate"), r.get("Reported EPS"), r.get("Surprise(%)")
                if pd.isna(rep):
                    continue  # דוח עתידי
                out.append({"ts": ts.strftime("%Y-%m-%d %H:%M"),
                            "est": None if pd.isna(est) else float(est), "eps": float(rep),
                            "sur": None if pd.isna(sur) else float(sur)})
            return t, out
        except Exception as ex:
            print(f"[earn] {t}: {ex}", flush=True)
            time.sleep(3 * (attempt + 1))
    return t, None


def earnings(tks):
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    todo = [t for t in tks if t not in cache.get("data", {}) or time.time() - cache.get("ts", 0) > 7 * 86400]
    data = dict(cache.get("data", {}))
    with ThreadPoolExecutor(6) as ex:
        for n, (t, rows) in enumerate(ex.map(fetch_one, todo), 1):
            if rows is not None:
                data[t] = rows
            if n % 50 == 0:
                print(f"[earn] {n}/{len(todo)}", flush=True)
    if todo:
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "updatedAt": datetime.now(timezone.utc).strftime("%d/%m %H:%M UTC"),
                       "data": data}, f, ensure_ascii=False)
    return data


def strat_earn(d, tk, rows, prio, min_sur=None, min_move=0.0, min_vol=None, hold=20, stop_atr=None):
    """אחרי דוח: יום התגובה = היום שבו השוק הגיב (דוח אחרי הסגירה -> יום המסחר הבא).
    תנאים: הפתעה ברווח (min_sur%), עלייה ביום התגובה (min_move), מחזור חריג (min_vol פי הממוצע).
    קנייה בפתיחה שאחרי יום התגובה, מכירה בסגירה אחרי `hold` ימים (או סטופ ATR)."""
    O, H, Lo, C, V = (d[k].values for k in ("Open", "High", "Low", "Close", "Volume"))
    A = B.atr(d).values
    VA = d["Volume"].rolling(20).mean().shift().values
    idx = d.index
    dates = np.array([x.date() for x in idx])
    out, busy_until = [], -1
    for r in sorted(rows, key=lambda x: x["ts"]):
        ts = pd.Timestamp(r["ts"])
        k = int(np.searchsorted(dates, ts.date()))  # היום של הדוח (או יום המסחר הבא)
        if k >= len(d) or k < 30:
            continue
        hr = ts.hour + ts.minute / 60
        if dates[k] == ts.date() and (hr >= 16 or hr == 0):  # אחרי הסגירה, או שעה לא ידועה: התגובה למחרת
            k += 1
        if k + 1 >= len(d) or k <= busy_until:
            continue
        move = C[k] / C[k - 1] - 1 if hr != 0 else C[k] / C[k - 2] - 1  # שעה לא ידועה: התגובה של שני הימים
        if min_sur is not None and (r.get("sur") is None or r["sur"] < min_sur):
            continue
        if move < min_move:
            continue
        if min_vol is not None and (np.isnan(VA[k]) or V[k] < min_vol * VA[k]):
            continue
        fi = k + 1
        px = O[fi]
        stop = px - stop_atr * A[k] if stop_atr and not np.isnan(A[k]) else -1.0
        j, done = fi, None
        while j < len(d):
            if Lo[j] <= stop:
                done = B.trade(tk, idx[fi], px, idx[j], min(O[j], stop), "סטופ", j - fi)
                break
            if j - fi + 1 >= hold:
                done = B.trade(tk, idx[fi], px, idx[j], C[j], "זמן", j - fi)
                break
            j += 1
        if done:
            pv = prio.iloc[k] if k < len(prio) else np.nan
            done["prio"] = float(r["sur"]) if r.get("sur") is not None else (float(pv) if not np.isnan(pv) else 0.0)
            out.append(done)
            busy_until = j
    return out


SPECS = {
    "beat5_20": ("דוח טוב + עלייה: החזקה 20 ימים", dict(min_sur=5, min_move=0.02, hold=20),
                 "רווח גבוה ב-5%+ מהציפיות, והמניה עלתה 2%+ ביום התגובה. קנייה למחרת, מכירה אחרי 20 ימי מסחר (חודש)"),
    "beat5_60": ("דוח טוב + עלייה: החזקה 60 ימים", dict(min_sur=5, min_move=0.02, hold=60),
                 "אותו איתות, החזקה של 60 ימי מסחר (עד הדוח הבא בערך)"),
    "beat10_gap_vol": ("הפתעה גדולה + קפיצה במחזור כפול", dict(min_sur=10, min_move=0.04, min_vol=2, hold=20),
                       "רווח גבוה ב-10%+ מהציפיות, קפיצה של 4%+ ומחזור פי 2 מהרגיל. החזקה 20 ימים"),
    "beat10_stop": ("הפתעה גדולה + קפיצה, עם סטופ", dict(min_sur=10, min_move=0.04, min_vol=2, hold=20, stop_atr=2),
                    "כמו הקודם, עם סטופ לוס של 2 ATR"),
    "beat_any_5": ("כל דוח מעל הציפיות: החזקה 5 ימים", dict(min_sur=0.01, min_move=0.0, hold=5),
                   "כל דוח שהרווח בו מעל הציפיות, בלי תנאי על המחיר. החזקה שבוע"),
    "gap_only": ("קפיצה ביום הדוח (בלי לבדוק את המספרים)", dict(min_move=0.05, min_vol=2, hold=20),
                 "המניה קפצה 5%+ במחזור כפול ביום התגובה לדוח, בלי קשר להפתעה. החזקה 20 ימים"),
}


def main():
    t0 = time.time()
    tks = B.tickers()
    data = B.download(tks)
    tks = [t for t in tks if t in data]
    spy = data["SPY"]["Close"]
    E = earnings(tks)
    first = min((pd.Timestamp(r["ts"]) for v in E.values() for r in v), default=pd.Timestamp(spy.index[0]))
    start = max(pd.Timestamp(first.date()) + pd.Timedelta(days=30), spy.index[0] + pd.Timedelta(days=400))
    start_date = str(start.date())
    print(f"earnings for {sum(1 for v in E.values() if v)} tickers, from {first.date()}; start {start_date}", flush=True)
    ENR = {t: R2.enrich(data[t], spy) for t in tks}
    RANK = pd.DataFrame({t: ENR[t]["ret"] for t in tks}).rank(axis=1, pct=True)
    S = {k: [] for k in SPECS}
    S["top30_nostop"] = []
    for n, t in enumerate(tks, 1):
        try:
            d = data[t]
            pr = RANK[t].reindex(d.index)
            for k, (_, kw, _) in SPECS.items():
                if E.get(t):
                    S[k] += strat_earn(d, t, E[t], pr, **kw)
            S["top30_nostop"] += B.strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], gap_up=0.03, no_stop=True)
        except Exception as ex:
            print(f"  skip {t}: {ex}", flush=True)
    for k in S:
        for tr in S[k]:
            tr["pct"] = round(tr["pct"] - B.COST, 3)
    # שילוב: הבוט + איתות הדוחות באותו תיק (מקום פנוי בתיק -> גם מניה שקפצה אחרי דוח)
    def tag(lst, boost):
        return [{**t, "prio": t.get("prio", 0) / 1000 + boost} for t in lst]
    bot_t, gap_t, big_t = S["top30_nostop"], S["gap_only"], S["beat10_gap_vol"]
    S["combo_bot_first"] = tag(bot_t, 10) + tag(gap_t, 0)
    S["combo_earn_first"] = tag(bot_t, 0) + tag(gap_t, 10)
    S["combo_big_first"] = tag(bot_t, 0) + tag(big_t, 10)
    COMBO8 = "combo_8slots"
    S[COMBO8] = tag(bot_t, 0) + tag(gap_t, 10)
    names = {k: (v[0], v[2]) for k, v in SPECS.items()}
    names["combo_bot_first"] = ("שילוב: הבוט קודם, דוחות במקום פנוי", "הבוט כרגיל; כשנשאר מקום פנוי בתיק קונים גם מניה שקפצה 5%+ במחזור כפול אחרי דוח (החזקה 20 ימים)")
    names["combo_earn_first"] = ("שילוב: דוחות קודם, הבוט במקום פנוי", "קפיצה אחרי דוח מקבלת עדיפות; שאר המקומות לאיתותי הבוט")
    names["combo_big_first"] = ("שילוב: הפתעה גדולה קודם, הבוט במקום פנוי", "הפתעה של 10%+ ברווח עם קפיצה במחזור כפול מקבלת עדיפות; שאר המקומות לבוט")
    names[COMBO8] = ("שילוב עם 8 מקומות (12.5% לעסקה)", "דוחות קודם והבוט במקום פנוי, אבל עם 8 עסקאות במקביל במקום 6")
    names["top30_nostop"] = ("הבוט היום (להשוואה, אותה תקופה)", "תיקון במגמה: RSI2<10, 30% החזקות, בלי סטופ")
    sp = spy[spy.index >= start_date]
    strategies = []
    for k, v in S.items():
        if not v:
            continue
        try:
            if k == "combo_8slots":
                p8 = B.portfolio_sim(v, data, start_date, 8, 0.125)
                port = {"p6": p8, "p10": B.portfolio_sim(v, data, start_date, 10, 0.10)}
            else:
                port = {"p6": B.portfolio_sim(v, data, start_date, 6, 1 / 6), "p10": B.portfolio_sim(v, data, start_date, 10, 0.10)}
        except Exception as ex:
            print(f"[portfolio] {k}: {ex}", flush=True)
            port = {}
        strategies.append({"key": k, "name": names[k][0], "desc": names[k][1], **B.stats(v, start_date), **port})
    out = {"updatedAt": datetime.now(timezone.utc).strftime("%d/%m %H:%M UTC"),
           "years": round(len(sp) / 252, 1), "from": start_date, "to": str(spy.index[-1].date()), "tickers": len(tks),
           "spy_return": round(float(sp.iloc[-1] / sp.iloc[0] - 1) * 100, 1),
           "spy_cagr": round(float((sp.iloc[-1] / sp.iloc[0]) ** (252 / max(len(sp), 1)) - 1) * 100, 1),
           "spy_dd": round(float(((sp - sp.cummax()) / sp.cummax()).min() * 100), 1),
           "universe": "earn", "buy_hold": B.buy_hold(data, tks, start_date), "runtime_sec": round(time.time() - t0),
           "cost": B.COST, "earn_tickers": sum(1 for v in E.values() if v),
           "notes": ["דוחות מ-Yahoo: תאריך, ציפיית הרווח והרווח בפועל",
                     "קנייה רק בפתיחה שאחרי יום התגובה לדוח (דוח אחרי הסגירה -> התגובה למחרת)",
                     f"עמלה + החלקה: {B.COST}% מכל עסקה", f"עמלת ברוקר ${B.FEE:g} לכל פקודה",
                     "תיק $10,000: עד 6 או 10 עסקאות במקביל; כשיש יותר איתותים - ההפתעה הגדולה קודם",
                     "רשימת S&P 500 של היום: מניות שנפלו מהמדד בדרך לא נכללות"],
           "strategies": strategies}
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({s["key"]: {"n": s.get("trades"), "exp": s.get("expectancy"), "p6": s.get("p6")} for s in strategies},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
