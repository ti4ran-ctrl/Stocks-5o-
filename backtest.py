"""backtest.py - בודק היסטורי (גרסאות: בלי סטופ, RSI2<5, עמלת ברוקר).
מריץ כמה אסטרטגיות על נתוני עבר יומיים ושומר את התוצאות ב-backtest_results.json.
שימוש: python backtest.py   (משתני סביבה: BT_YEARS=3, BT_TICKERS="AAPL,MSFT", BT_STEP=1, BT_UNIVERSE=list|sp500)

הנחות חשובות (כדי שהתוצאות יהיו הוגנות):
- איתות מחושב על סגירת יום t; ביצוע רק מיום t+1 ואילך (אין הצצה לעתיד במחירים).
- נתונים פונדמנטליים (info) הם המצב של היום, כי אין היסטוריה חינמית שלהם. חדשות ו-SEC לא נכללים.
- בנר יומי אחד שבו נגעו גם הסטופ וגם היעד - מניחים שהסטופ נפגע קודם (שמרני).
- עמלה + החלקה: BT_COST אחוז מורד מכל עסקה (ברירת מחדל 0.2).
"""
import os, json, math, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf
import scanner as sc
import rsi2lib as R2

OK, BRK = "מאושר לכניסה", "המתן לפריצה בשער"
YEARS = max(1, min(10, int(os.getenv("BT_YEARS", "3") or 3)))
STEP = max(1, int(os.getenv("BT_STEP", "1") or 1))  # 1 = כל יום; 2 = כל יומיים (מהיר יותר)
TARGET = sc.DEFAULT_PROFIT_TARGET_PCT
WARM = 260
FEE = max(0.0, float(os.getenv("BT_FEE", "1") or 1))  # עמלת ברוקר בדולרים לכל פקודה (קנייה או מכירה)
COST = max(0.0, float(os.getenv("BT_COST", "0.2") or 0.2))  # עמלה + החלקה באחוזים לעסקה שלמה (קנייה+מכירה)
UNIVERSE = (os.getenv("BT_UNIVERSE", "list") or "list").strip().lower()
OUT_FILE = "backtest_results_sp500.json" if UNIVERSE == "sp500" else "backtest_results.json"


def sp500():
    """רשימת מניות S&P 500 הנוכחית (שני מקורות, ליתר ביטחון)."""
    import io, requests
    srcs = ["https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"]
    for u in srcs:
        try:
            r = requests.get(u, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text)) if u.endswith(".csv") else pd.read_html(io.StringIO(r.text))[0]
            tks = [str(t).strip().upper().replace(".", "-") for t in df["Symbol"].dropna()]
            if len(tks) > 400:
                print(f"S&P 500: {len(tks)} מניות", flush=True)
                return list(dict.fromkeys(tks))
        except Exception as ex:
            print(f"[sp500] {u}: {ex}", flush=True)
    raise SystemExit("לא הצלחתי להוריד את רשימת S&P 500")


def tickers():
    raw = os.getenv("BT_TICKERS", "").strip()
    if raw:
        return [t.strip().upper() for t in raw.split(",") if t.strip()]
    if UNIVERSE == "sp500":
        return sp500()
    try:
        cfg = json.load(open("config.json", encoding="utf-8"))
        extra = [str(t).upper() for t in cfg.get("watchlist", [])]
    except Exception:
        extra = []
    return list(dict.fromkeys(sc.BASE_UNIVERSE + extra))


EXTRA = ["EFA", "AGG", "BIL"]  # מניות העולם, אג"ח, מזומן (למומנטום כפול)


def download(tks):
    allt = tks + ["SPY", "^VIX"] + EXTRA
    out = {}
    for i in range(0, len(allt), 100):  # במנות של 100 - יציב יותר ברשימות גדולות
        part = allt[i:i + 100]
        for attempt in range(3):
            try:
                df = yf.download(part, period=f"{YEARS + 1}y", interval="1d",
                                 auto_adjust=True, group_by="ticker", progress=False, threads=True)
                break
            except Exception as ex:
                print(f"[download] {ex}", flush=True); time.sleep(10 * (attempt + 1)); df = None
        if df is None:
            continue
        for t in part:
            try:
                d = (df[t] if len(part) > 1 else df).dropna(subset=["Open", "High", "Low", "Close"]).copy()
                if len(d) > WARM + 30:
                    out[t] = d
            except Exception:
                pass
    return out


def buy_hold(data, tks, start_date):
    """המבחן ההוגן: קונים את כל המניות של הבדיקה בסכום שווה ביום הראשון ומחזיקים עד הסוף."""
    days = data["SPY"].index[data["SPY"].index >= pd.Timestamp(start_date)]
    cols = {}
    for t in tks:
        c = data[t]["Close"].reindex(days).ffill()
        if c.notna().iloc[0]:
            cols[t] = c / c.iloc[0]
    if not cols:
        return {}
    eq = pd.DataFrame(cols).mean(axis=1)
    yrs = max(len(eq) / 252, 0.1)
    return {"ret": round(float(eq.iloc[-1] - 1) * 100, 1), "cagr": round(float(eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1),
            "dd": round(float(((eq - eq.cummax()) / eq.cummax()).min() * 100), 1), "n": len(cols)}


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(d, n=14):
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def regime_series(data):
    spy = data["SPY"]["Close"]
    vix = data["^VIX"]["Close"].reindex(spy.index).ffill()
    ok = (spy > spy.rolling(200).mean()) & (spy > spy.rolling(50).mean()) & (vix < 25)
    trend = spy > spy.rolling(200).mean()
    return ok, trend, spy, vix


def bench_at(spy, vix, i):
    c = spy.iloc[: i + 1]
    if len(c) < 22:
        return {}
    last, prev = float(c.iloc[-1]), float(c.iloc[-2])
    return {"spy": {"last": last, "chg_pct": (last / prev - 1) * 100, "ret_20d": last / float(c.iloc[-21]) - 1,
                    "above_sma20": last > float(c.rolling(20).mean().iloc[-1])},
            "vix": {"last": float(vix.iloc[i])}}


def trade(tk, ent_date, px, exit_date, ex, reason, days):
    return {"ticker": tk, "in": str(ent_date.date()), "out": str(exit_date.date()), "entry": round(px, 2),
            "exit": round(ex, 2), "pct": round((ex / px - 1) * 100, 2), "days": days, "reason": reason}


def run_bracket(d, tk, start, entry, stop, target, side, trail, confirm, ttl=3, max_hold=30):
    """פקודה ממתינה + סטופ/יעד על נרות יומיים. מחזיר (trade או None, אינדקס סיום)."""
    O, H, Lo, C = d["Open"].values, d["High"].values, d["Low"].values, d["Close"].values
    n, i, filled, px, fi = len(d), start, False, None, None
    while i < n and i < start + ttl and not filled:
        if confirm and side == "below":
            if Lo[i] <= stop:
                return None, i
            if Lo[i] <= entry and C[i] >= entry:
                px, fi, filled = C[i], i, True
                break
        else:
            hit = Lo[i] <= entry if side == "below" else H[i] >= entry
            if hit:
                px = min(O[i], entry) if side == "below" else max(O[i], entry)
                if confirm and px <= stop:  # נפתחה מתחת לסטופ
                    return None, i
                fi, filled = i, True
                break
        i += 1
    if not filled:
        return None, i
    st = stop
    j = fi + (1 if confirm and side == "below" else 0)
    while j < n:
        if Lo[j] <= st:
            ex = min(O[j], st)
            return trade(tk, d.index[fi], px, d.index[j], ex, "סטופ" if st < px else "סטופ באיזון", j - fi), j
        if H[j] >= target:
            return trade(tk, d.index[fi], px, d.index[j], max(O[j], target), "יעד", j - fi), j
        if trail and H[j] >= px + 0.5 * (target - px):
            st = max(st, px * 1.002)
        if j - fi >= max_hold:
            return trade(tk, d.index[fi], px, d.index[j], C[j], "זמן", j - fi), j
        j += 1
    return None, n


def strat_66(data, tk, info, spy, vix, reg_ok, new_rules):
    d = data[tk]
    trades, i, cool = [], WARM, -1
    idx = d.index
    rg = reg_ok.reindex(idx).fillna(False).astype(bool).values
    spos = spy.index.searchsorted(idx, side="right") - 1
    while i < len(d) - 1:
        if new_rules and (not rg[i] or i < cool):
            i += STEP
            continue
        win = d.iloc[i - WARM + 1: i + 1]
        try:
            e66 = sc.run_66_checks_before_entry_exit(win, info, bench_at(spy, vix, int(spos[i])), {}, {}, TARGET)
            e = sc.compute_entry_exit_after_66_checks(e66, TARGET)
        except Exception:
            i += STEP
            continue
        if e["gateVerdict"] in (OK, BRK) and e["weightedScore"] >= sc.MIN_SCORE_TO_ALERT:
            side = "above" if e["entry"] > e["price"] * 1.001 else "below"
            t, end = run_bracket(d, tk, i + 1, e["entry"], e["stopLoss"], e["targetPrice"], side, True, new_rules)
            if t:
                trades.append(t)
                if new_rules and t["pct"] < 0:
                    cool = end + 5
            i = max(end, i + 1)
        else:
            i += STEP
    return trades


def strat_rsi2(data, tk, en, rg, mode, rank=None, gap_up=None, gap_dn=None, buy_close=False, sell_close=False,
               no_stop=False, rsi_max=None):
    """אותם כללים בדיוק כמו בבוט (rsi2lib). כניסה ויציאה בפתיחה של היום שאחרי האיתות."""
    d = data[tk]
    O, Lo = d["Open"].values, d["Low"].values
    cl, s200, s5, r2, at, rs = (en[k].values for k in ("close", "s200", "s5", "r2", "atr", "rs"))
    rk = rank.reindex(d.index).values if rank is not None else None
    trades, i, n = [], WARM, len(d)
    while i < n - 1:
        if (rg is None or rg[i]) and (rsi_max is None or r2[i] < rsi_max) and \
                R2.entry_signal(cl[i], s200[i], r2[i], rs[i], rk[i] if rk is not None else None, mode):
            if buy_close:  # קונים ברבע השעה האחרונה של יום האיתות, במחיר הסגירה
                fi, px = i, cl[i]
                j = i + 1
            else:
                fi = i + 1
                gap = O[fi] / cl[i] - 1  # פער הפתיחה מול מחיר האיתות
                if (gap_up is not None and gap > gap_up) or (gap_dn is not None and gap < -gap_dn):
                    i += 1  # מדלגים על הקנייה
                    continue
                px = O[fi]
                j = fi
            stop, done = (-1.0 if no_stop else px - R2.ATR_STOP * at[i]), None
            while j < n:
                if Lo[j] <= stop:
                    done = trade(tk, d.index[fi], px, d.index[j], min(O[j], stop), "סטופ", j - fi); break
                if R2.exit_signal(cl[j], s5[j], j - fi + (0 if buy_close else 1)):
                    if sell_close:  # מוכרים בסגירה של יום ההתאוששות
                        done = trade(tk, d.index[fi], px, d.index[j], cl[j],
                                     "התאוששות" if cl[j] > s5[j] else "זמן", j - fi)
                    elif j + 1 < n:
                        done = trade(tk, d.index[fi], px, d.index[j + 1], O[j + 1],
                                     "התאוששות" if cl[j] > s5[j] else "זמן", j + 1 - fi)
                    j += 1
                    break
                j += 1
            if done:
                done["prio"] = float(rk[i]) if rk is not None and not np.isnan(rk[i]) else float(rs[i]) if not np.isnan(rs[i]) else 0.0
                trades.append(done)
            i = j + 1
        else:
            i += 1
    return trades


def strat_breakout(data, tk, reg_ok):
    d = data[tk]
    c, v = d["Close"], d["Volume"]
    hh, va, a = d["High"].rolling(20).max().shift(), v.rolling(20).mean(), atr(d)
    O, H, Lo, C = d["Open"].values, d["High"].values, d["Low"].values, c.values
    rg = reg_ok.reindex(d.index).fillna(False).astype(bool).values
    trades, i = [], WARM
    while i < len(d) - 1:
        if rg[i] and C[i] > hh.iloc[i] and v.iloc[i] > 1.5 * va.iloc[i]:
            fi = i + 1
            px = O[fi]
            stop, target = px - 2 * a.iloc[i], px + 4 * a.iloc[i]
            st, j, done = stop, fi, None
            while j < len(d):
                if Lo[j] <= st:
                    done = trade(tk, d.index[fi], px, d.index[j], min(O[j], st), "סטופ", j - fi); break
                if H[j] >= target:
                    done = trade(tk, d.index[fi], px, d.index[j], max(O[j], target), "יעד", j - fi); break
                if C[j] - 2 * a.iloc[j] > st:  # סטופ נגרר
                    st = C[j] - 2 * a.iloc[j]
                if j - fi >= 20:
                    done = trade(tk, d.index[fi], px, d.index[j], C[j], "זמן", j - fi); break
                j += 1
            if done:
                trades.append(done)
            i = j + 1
        else:
            i += 1
    return trades


def _monthly(idx):
    return [k for k in range(WARM, len(idx)) if idx[k].month != idx[k - 1].month]


def strat_momentum(data, tks, top=10, trend=False):
    """מומנטום חודשי (כמו קרנות מומנטום): בתחילת כל חודש קונים את `top` המניות שעלו הכי הרבה
    ב-12 החודשים האחרונים (בלי החודש האחרון), ומחזיקים עד תחילת החודש הבא.
    trend=True: כש-S&P 500 מתחת לממוצע 200 - יושבים במזומן באותו חודש."""
    spy = data["SPY"]
    idx = spy.index
    C = pd.DataFrame({t: data[t]["Close"] for t in tks}).reindex(idx)
    O = pd.DataFrame({t: data[t]["Open"] for t in tks}).reindex(idx)
    mom = C.shift(21) / C.shift(252) - 1
    sc_, sma = spy["Close"].values, spy["Close"].rolling(200).mean().values
    reb = _monthly(idx)
    sel = []
    for a in reb:
        s_ = a - 1
        if trend and sc_[s_] < sma[s_]:
            sel.append({}); continue
        m = mom.iloc[s_].dropna()
        m = m[O.iloc[a].reindex(m.index).notna()]
        sel.append(m.nlargest(top).to_dict())
    trades = []
    for n, a in enumerate(reb):
        b = reb[n + 1] if n + 1 < len(reb) else len(idx) - 1
        if b <= a:
            continue
        prev = sel[n - 1] if n else {}
        nxt = sel[n + 1] if n + 1 < len(sel) else {}
        for t, mv in sel[n].items():
            pi, po = O[t].iloc[a], O[t].iloc[b]
            if np.isnan(pi) or np.isnan(po) or pi <= 0:
                continue
            tr = trade(t, idx[a], pi, idx[b], po, "החלפה חודשית", b - a)
            tr["prio"] = float(mv)
            tr["cf"] = 0.5 * (t not in prev) + 0.5 * (t not in nxt)  # עמלה רק כשבאמת קונים/מוכרים
            trades.append(tr)
    return trades


def strat_dual(data):
    """מומנטום כפול (Antonacci): כל חודש - מניות ארה"ב (SPY) או מניות העולם (EFA), מה שעלה יותר ב-12 חודשים.
    אם שניהם עלו פחות ממזומן (BIL) - עוברים לאג"ח (AGG). כל התיק בנכס אחד."""
    if any(x not in data for x in ("EFA", "AGG", "BIL")):
        return []
    idx = data["SPY"].index
    C = {t: data[t]["Close"].reindex(idx).ffill().values for t in ("SPY", "EFA", "AGG", "BIL")}
    O = {t: data[t]["Open"].reindex(idx).ffill().values for t in ("SPY", "EFA", "AGG", "BIL")}
    reb = _monthly(idx)
    pick = []
    for a in reb:
        s_ = a - 1
        r = {t: C[t][s_] / C[t][s_ - 252] - 1 for t in ("SPY", "EFA", "BIL")}
        best = "SPY" if r["SPY"] >= r["EFA"] else "EFA"
        pick.append(best if r[best] > r["BIL"] else "AGG")
    trades = []
    for n, a in enumerate(reb):
        b = reb[n + 1] if n + 1 < len(reb) else len(idx) - 1
        if b <= a:
            continue
        t = pick[n]
        tr = trade(t, idx[a], O[t][a], idx[b], O[t][b], "החלפה חודשית", b - a)
        tr["prio"] = 1.0
        tr["cf"] = 0.5 * (n == 0 or pick[n - 1] != t) + 0.5 * (n + 1 >= len(pick) or pick[n + 1] != t)
        trades.append(tr)
    return trades


def curve_stats(eq, capital, days):
    yrs = max(days / 252, 0.1)
    peak = np.maximum.accumulate(eq)
    return {"final": round(float(eq[-1]), 0), "ret": round(float(eq[-1] / capital - 1) * 100, 1),
            "cagr": round(float((eq[-1] / capital) ** (1 / yrs) - 1) * 100, 1),
            "dd": round(float(((eq - peak) / peak).min() * 100), 1)}


def portfolio_sim(trades, data, start_date, slots, frac, capital=10000.0, curve=False):
    """תיק אמיתי: $10,000, עד `slots` עסקאות במקביל, כל עסקה = `frac` מהשווי הנוכחי (ריבית דריבית).
    כשיש יותר איתותים ממקומות פנויים - נבחרות החזקות ביותר, בדיוק כמו בבוט."""
    days = data["SPY"].index[data["SPY"].index >= pd.Timestamp(start_date)]
    if not len(days):
        return {}
    closes = {t: data[t]["Close"].reindex(days, method="ffill").values for t in data}
    pos_ix = {d: k for k, d in enumerate(days)}
    by_in = {}
    for t in trades:
        if t["in"] >= start_date:
            by_in.setdefault(t["in"], []).append(t)
    cash, open_, eq_curve, taken = capital, [], [], []
    for k, d in enumerate(days):
        ds = str(d.date())
        for p in [p for p in open_ if p["t"]["out"] <= ds]:  # יציאות של היום
            cash += p["amt"] * (1 + p["t"]["pct"] / 100) - FEE * (capital / 10000.0)
            open_.remove(p)
            taken.append(p["t"])
        held = {p["t"]["ticker"] for p in open_}
        mtm = lambda: cash + sum(p["sh"] * (closes[p["t"]["ticker"]][k] if not np.isnan(closes[p["t"]["ticker"]][k]) else p["t"]["entry"]) for p in open_)
        for t in sorted(by_in.get(ds, []), key=lambda x: -x.get("prio", 0)):
            if len(open_) >= slots:
                break
            if t["ticker"] in held:
                continue
            amt = min(cash, mtm() * frac)
            if amt < mtm() * frac * 0.5 or t["entry"] <= 0:
                break  # אין מספיק מזומן
            cash -= amt + FEE * (capital / 10000.0)
            open_.append({"t": t, "amt": amt, "sh": amt / t["entry"]})
            held.add(t["ticker"])
        eq_curve.append(mtm())
    eq = np.array(eq_curve)
    if curve:
        return eq, taken
    peak = np.maximum.accumulate(eq)
    yrs = max(len(days) / 252, 0.1)
    p = np.array([t["pct"] for t in taken]) if taken else np.array([0.0])
    w, l = (p > 0).sum(), (p < 0).sum()
    return {"final": round(float(eq[-1]), 0), "ret": round(float(eq[-1] / capital - 1) * 100, 1),
            "cagr": round(float((eq[-1] / capital) ** (1 / yrs) - 1) * 100, 1),
            "dd": round(float(((eq - peak) / peak).min() * 100), 1), "taken": len(taken),
            "win_rate": round(w / max(1, w + l) * 100, 1)}


def stats(trades, start_date):
    tr = [t for t in trades if t["in"] >= start_date]
    tr.sort(key=lambda t: t["out"])
    if not tr:
        return {"trades": 0}
    p = np.array([t["pct"] for t in tr])
    w, l = p[p > 0], p[p < 0]
    cum = np.cumsum(p / 100 * 0.1)  # כל עסקה = 10% מהתיק
    eq = 1 + cum
    dd = float(((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)).min() * 100)
    years = {}
    for t in tr:
        y = t["out"][:4]
        years.setdefault(y, []).append(t["pct"])
    by_tk = {}
    for t in tr:
        by_tk.setdefault(t["ticker"], []).append(t["pct"])
    rank = sorted(((k, round(sum(v), 1), len(v)) for k, v in by_tk.items()), key=lambda x: -x[1])
    return {
        "trades": len(tr),
        "win_rate": round(len(w) / max(1, len(w) + len(l)) * 100, 1),
        "avg_win": round(float(w.mean()), 2) if len(w) else 0.0,
        "avg_loss": round(float(l.mean()), 2) if len(l) else 0.0,
        "expectancy": round(float(p.mean()), 2),
        "profit_factor": round(float(w.sum() / -l.sum()), 2) if len(l) and l.sum() else None,
        "avg_days": round(float(np.mean([t["days"] for t in tr])), 1),
        "portfolio_return": round(float(cum[-1] * 100), 1),
        "max_drawdown": round(dd, 1),
        "by_year": {y: {"trades": len(v), "win_rate": round(sum(1 for x in v if x > 0) / len(v) * 100, 1),
                        "avg": round(float(np.mean(v)), 2)} for y, v in sorted(years.items())},
        "best_tickers": rank[:5], "worst_tickers": rank[-5:][::-1],
        "last_trades": tr[-15:][::-1],
    }


def main():
    t0 = time.time()
    tks = tickers()
    data = download(tks)
    tks = [t for t in tks if t in data]
    reg_ok, reg_trend, spy, vix = regime_series(data)
    start_date = str(spy.index[-1].date().replace(year=spy.index[-1].year - YEARS))
    big = len(tks) > 150  # ברשימה גדולה מדלגים על 66 הבדיקות (איטי מאוד, וכבר יודעים שאין להן יתרון)
    infos = {}
    for t in ([] if big else tks):
        try:
            infos[t] = yf.Ticker(t).info or {}
        except Exception:
            infos[t] = {}
    ENR = {t: R2.enrich(data[t], spy) for t in tks}
    RANK = pd.DataFrame({t: ENR[t]["ret"] for t in tks}).rank(axis=1, pct=True)
    S = {k: [] for k in ("current", "current_new", "rsi2", "rsi2_regime", "rsi2_rs", "rsi2_top30", "top30_gapup3", "top30_gap_band", "top30_buyclose", "top30_close_close", "breakout",
                                "top30_nostop", "top30_rsi5", "top30_rsi5_nostop")}
    for n, t in enumerate(tks, 1):
        print(f"[{n}/{len(tks)}] {t}", flush=True)
        try:
            if not big:
                S["current"] += strat_66(data, t, infos[t], spy, vix, reg_ok, False)
                S["current_new"] += strat_66(data, t, infos[t], spy, vix, reg_ok, True)
            rg = reg_trend.reindex(data[t].index).fillna(False).astype(bool).values
            S["rsi2"] += strat_rsi2(data, t, ENR[t], None, "none")
            S["rsi2_regime"] += strat_rsi2(data, t, ENR[t], rg, "none")
            S["rsi2_rs"] += strat_rsi2(data, t, ENR[t], None, "spy")
            S["rsi2_top30"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t])
            S["top30_gapup3"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], gap_up=0.03)
            S["top30_nostop"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], gap_up=0.03, no_stop=True)
            S["top30_rsi5"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], gap_up=0.03, rsi_max=5)
            S["top30_rsi5_nostop"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], gap_up=0.03, no_stop=True, rsi_max=5)
            S["top30_buyclose"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], buy_close=True)
            S["top30_close_close"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], buy_close=True, sell_close=True)
            S["top30_gap_band"] += strat_rsi2(data, t, ENR[t], None, "top30", RANK[t], gap_up=0.03, gap_dn=0.05)
            S["breakout"] += strat_breakout(data, t, reg_ok)
        except Exception as ex:
            print(f"  skip {t}: {ex}")
    try:
        S["mom10"] = strat_momentum(data, tks, 10)
        S["mom10_trend"] = strat_momentum(data, tks, 10, trend=True)
        S["dual"] = strat_dual(data)
    except Exception as ex:
        print(f"[momentum] {ex}")
    for k in S:  # מורידים עמלה + החלקה מכל עסקה (במומנטום: רק כשבאמת קונים/מוכרים)
        for tr in S[k]:
            tr["pct"] = round(tr["pct"] - COST * tr.get("cf", 1), 3)
    names = {
        "current": ("המערכת הנוכחית (66 בדיקות)", "כמו הבוט לפני השינויים: פקודה ממתינה לשער, סטופ ויעד של המערכת"),
        "current_new": ("66 בדיקות + הכללים החדשים", "סינון שוק, כניסה רק אחרי היפוך, ביטול בפער, הפסקה אחרי הפסד"),
        "rsi2": ("תיקון במגמה (RSI 2)", "מניה מעל ממוצע 200, ירידה חדה קצרה (RSI2<10). יציאה כשחוזרת מעל ממוצע 5 או אחרי 10 ימים"),
        "rsi2_regime": ("תיקון במגמה + סינון שוק", "כמו הקודם, רק כש-S&P 500 מעל ממוצע 200"),
        "rsi2_rs": ("תיקון במגמה + חזקה מהשוק", "רק מניות שעלו יותר מ-S&P 500 בחצי השנה האחרונה"),
        "rsi2_top30": ("תיקון במגמה + 30% החזקות", "רק מניות שנמצאות ב-30% העליונים ברשימה לפי עלייה בחצי שנה"),
        "top30_gapup3": ("הבוט היום: 30% החזקות + בלי פער למעלה", "כמו 30% החזקות, אבל לא קונים אם הפתיחה גבוהה ביותר מ-3% מהאיתות. סטופ 3 ATR"),
        "top30_nostop": ("הבוט בלי סטופ לוס", "אותם כללים כמו הבוט, אבל בלי סטופ: יוצאים רק בהתאוששות מעל ממוצע 5 או אחרי 10 ימים"),
        "top30_rsi5": ("הבוט + רק ירידות עמוקות (RSI2<5)", "אותם כללים כמו הבוט, אבל קונים רק כש-RSI2 מתחת ל-5. פחות עסקאות"),
        "top30_rsi5_nostop": ("ירידות עמוקות + בלי סטופ", "RSI2 מתחת ל-5 ובלי סטופ לוס"),
        "top30_gap_band": ("30% החזקות + בלי פערים חריגים", "לא קונים אם הפתיחה גבוהה ביותר מ-3% או נמוכה ביותר מ-5% מהאיתות"),
        "top30_buyclose": ("30% החזקות + קנייה בסגירה", "קונים ברבע השעה האחרונה של יום האיתות במקום בפתיחה של מחר. מוכרים בפתיחה כרגיל"),
        "top30_close_close": ("30% החזקות + קנייה ומכירה בסגירה", "קונים בסגירה של יום האיתות, ומוכרים בסגירה של יום ההתאוששות (לא מחכים לבוקר)"),
        "mom10": ("מומנטום חודשי (10 החזקות)", "כמו קרנות מומנטום: בתחילת כל חודש מחזיקים את 10 המניות שעלו הכי הרבה בשנה האחרונה"),
        "mom10_trend": ("מומנטום חודשי + מסנן מגמה", "כמו הקודם, אבל כש-S&P 500 מתחת לממוצע 200 יושבים במזומן"),
        "dual": ("מומנטום כפול (Antonacci)", "כל התיק בנכס אחד: מניות ארה\"ב או מניות העולם (החזק מביניהם), או אג\"ח כששניהם חלשים. החלפה פעם בחודש"),
        "combo": ("שילוב: חצי מומנטום + חצי הבוט", "חצי מהתיק במומנטום חודשי וחצי בשיטת הבוט (30% החזקות + בלי פער למעלה)"),
        "breakout": ("פריצה עם נפח", "סגירה מעל שיא 20 יום בנפח גבוה, סטופ 2 ATR נגרר, יעד 4 ATR"),
    }
    spy_ret = float(spy.iloc[-1] / spy[spy.index >= start_date].iloc[0] - 1) * 100
    sp = spy[spy.index >= start_date]
    spy_dd = float(((sp - sp.cummax()) / sp.cummax()).min() * 100)
    spy_cagr = float((sp.iloc[-1] / sp.iloc[0]) ** (252 / max(len(sp), 1)) - 1) * 100
    BH = buy_hold(data, tks, start_date)
    PORT = {}
    for k in S:
        try:
            if k == "dual":  # כל התיק בנכס אחד
                one = portfolio_sim(S[k], data, start_date, 1, 1.0)
                PORT[k] = {"p6": one, "p10": one}
            else:
                PORT[k] = {"p6": portfolio_sim(S[k], data, start_date, 6, 1 / 6), "p10": portfolio_sim(S[k], data, start_date, 10, 0.10)}
        except Exception as ex:
            print(f"[portfolio] {k}: {ex}"); PORT[k] = {}
    try:  # שילוב: $5,000 במומנטום + $5,000 בשיטת הבוט, מחושב כתיק אחד
        if S.get("mom10") and S.get("top30_gapup3"):
            nd = int((data["SPY"].index >= pd.Timestamp(start_date)).sum())
            out_c = {}
            for key, sl_b in (("p6", 6), ("p10", 5)):
                e1, _ = portfolio_sim(S["mom10"], data, start_date, 5, 0.2, 5000.0, curve=True)
                e2, _ = portfolio_sim(S["top30_gapup3"], data, start_date, sl_b, 1 / sl_b, 5000.0, curve=True)
                out_c[key] = curve_stats(e1 + e2, 10000.0, nd)
            S["combo"] = S["mom10"] + S["top30_gapup3"]
            PORT["combo"] = out_c
    except Exception as ex:
        print(f"[combo] {ex}")
    out = {"updatedAt": datetime.now(timezone.utc).strftime("%d/%m %H:%M UTC"), "years": YEARS, "from": start_date,
           "to": str(spy.index[-1].date()), "tickers": len(tks), "spy_return": round(spy_ret, 1), "spy_cagr": round(spy_cagr, 1), "spy_dd": round(spy_dd, 1),
           "universe": UNIVERSE, "buy_hold": BH,
           "runtime_sec": round(time.time() - t0),
           "cost": COST,
           "notes": ["איתות בסגירה, ביצוע מהיום הבא", f"עמלה + החלקה: {COST}% מכל עסקה" if COST else "בלי החלקה",
                     f"עמלת ברוקר ${FEE:g} לכל פקודה (קנייה ומכירה) בתיק $10,000", "פונדמנטלים לפי המצב הנוכחי; חדשות ו-SEC לא נכללים",
                     "תיק $10,000: עד 6 או 10 עסקאות במקביל, החזקות ביותר קודם, עם ריבית דריבית"],
           "strategies": [{"key": k, "name": names[k][0], "desc": names[k][1], **stats(v, start_date), **PORT.get(k, {})} for k, v in S.items() if v]}
    if UNIVERSE == "sp500":
        out["notes"].append("רשימת S&P 500 של היום: מניות שנפלו מהמדד בדרך לא נכללות, אז גם כאן יש הטיה קלה לטובה")
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({s["key"]: {k: s.get(k) for k in ("trades", "win_rate", "expectancy", "portfolio_return")} for s in out["strategies"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
