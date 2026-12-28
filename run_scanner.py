"""run_scanner.py - מנוע חדש. משתמש בלוגיקת 66 הבדיקות של scanner.py ללא שינוי.
בוט + תיק ידני: סימולציה על נרות 5 דקות, כך שלא מפספסים נגיעה בשער כניסה/סטופ/יעד בין הרצות."""
import os, json, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf
import scanner as sc
import rsi2lib as R2

CFG, BOT, MORD, MST = "config.json", "demo_portfolio.json", "manual_orders.json", "manual_state.json"
BOT_LONG = "demo_portfolio_long.json"  # הבוט השני: מגמה ארוכה (צלב הזהב)
SCAN, MSCAN = "latest_scan.json", "manual_scan.json"
SP500_FILE = "sp500.json"
OK, BRK = "מאושר לכניסה", "המתן לפריצה בשער"
DEF_BOT = {"enabled": True, "initial_capital": 10000, "reset_id": "", "max_positions": 6,
           "per_trade_pct": 16.7, "min_score": 0.65, "order_ttl_days": 3, "actions": [],
           "max_per_sector": 2, "market_filter": True, "confirm_entry": True,
           "strategy": "rsi2", "rs_filter": "spy", "rsi2_market_filter": False,
           "gap_up_max": 0.03, "universe": "sp500",
           "rsi2_stop": False}  # בדיקת עבר 5 שנים: בלי סטופ לוס התשואה גבוהה יותר והירידה המקסימלית קטנה יותר
DEF_LONG = {"enabled": True, "initial_capital": 10000, "reset_id": "", "max_positions": 6,
            "per_trade_pct": 16.7, "actions": [], "max_hold_days": 250}
LONG_OWNER = "בוט ארוך"
EV, _B = [], {}


def jload(p, d):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return d


def jsave(p, o):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=2)


def stamp():
    return datetime.now(timezone.utc).strftime("%d/%m %H:%M UTC")


def get_bars(t):
    if t not in _B:
        try:
            df = yf.download(t, period="5d", interval="5m", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            df.index = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
        except Exception:
            df = pd.DataFrame()
        _B[t] = df
    return _B[t]


def price_of(t, ev, fb):
    b = get_bars(t)
    if len(b):
        return float(b["Close"].iloc[-1])
    return float(ev[t]["price"]) if t in ev else float(fb)


def price_at(t, ts, ev, fb):
    b = get_bars(t)
    if len(b):
        p = b[b.index <= pd.Timestamp(ts, unit="s", tz="UTC")]
        return float(p["Close"].iloc[-1]) if len(p) else float(b["Close"].iloc[0])
    return price_of(t, ev, fb)


FEE_PCT, FEE_USD = 0.1, 1.0  # כמו בבדיקת העבר: 0.1% עמלה+החלקה לעסקה הלוך-חזור, ו-$1 לכל פקודה


def trade_fee(o):
    """עמלות לעסקה של הבוט: 0.1% מהסכום + $1 בקנייה + $1 במכירה. לתיק הידני אין עמלות."""
    if not str(o.get("owner", "")).startswith("בוט"):
        return 0.0
    return round(o["fill"] * o["shares"] * FEE_PCT / 100 + 2 * FEE_USD, 2)


def apply_fee(o):
    """מוריד עמלות מעסקה סגורה (פעם אחת בלבד, גם לעסקאות ישנות)."""
    if o.get("status") != "closed" or "fee" in o:
        return
    fee = trade_fee(o)
    gross = round((o["exit"] - o["fill"]) * o["shares"], 2)
    pnl = round(gross - fee, 2)
    cost = o["fill"] * o["shares"]
    o.update(fee=fee, gross_pnl=gross, pnl_dollar=pnl, pnl_pct=round(pnl / cost * 100, 2) if cost else 0.0,
             result="WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "BE"))


def close(o, px, reason):
    px = round(float(px), 2)
    o.update(status="closed", exit=px, reason=reason, closed_at=stamp(), closed_ts=time.time())
    apply_fee(o)
    pnl = o["pnl_dollar"]
    fee = f" (אחרי עמלות ${o['fee']:.2f})" if o.get("fee") else ""
    EV.append(f"{'✅' if pnl > 0 else '🛑'} [{o['owner']}] נמכרה <b>{o['ticker']}</b> ב-${px:.2f} "
              f"(כניסה ${o['fill']:.2f}) | <b>{pnl:+.2f}$</b>{fee} — {reason}")


def advance(o):
    """מריץ את הפקודה על כל הנרות מאז הבדיקה האחרונה. סטופ נבדק לפני יעד (שמרני)."""
    b = get_bars(o["ticker"])
    if not len(b) or o["status"] not in ("pending", "open"):
        return
    since = o.get("last_ts") or o["created_ts"]
    b = b[b.index >= pd.Timestamp(since, unit="s", tz="UTC")]
    for ts, r in b.iterrows():
        op, hi, lo, cl = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
        if o["status"] == "pending" and o.get("type") == "mkt":  # קנייה בשוק בנר הבא
            px = op
            gmax = o.get("gap_up_max")
            if gmax and px > o["entry"] * (1 + gmax):  # נפתחה בפער גבוה - ההתאוששות כבר קרתה, מדלגים
                o.update(status="cancelled", reason=f"נפתחה {(px / o['entry'] - 1) * 100:.1f}% מעל האיתות")
                EV.append(f"⏭️ [{o['owner']}] דילוג על <b>{o['ticker']}</b> — נפתחה ב-${px:.2f}, "
                          f"{(px / o['entry'] - 1) * 100:.1f}% מעל האיתות (${o['entry']:.2f})")
                break
            o.update(status="open", fill=round(px, 2), shares=round(o["amount"] / px, 4), opened_at=stamp(),
                     opened_ts=ts.timestamp())
            if o.get("atr_stop"):
                o["stop"] = round(px - o["atr_stop"], 2)
            EV.append(f"🎯 [{o['owner']}] נקנתה <b>{o['ticker']}</b> ב-${px:.2f} (${o['amount']:.0f})")
        elif o["status"] == "pending":
            below = o["side"] == "below"
            stop0 = float(o.get("stop") or 0)
            if below and o.get("confirm"):
                # לא "תופסים סכין נופלת": מחכים שהמחיר יגע בשער ואז ייסגר נר מעליו
                if lo <= o["entry"]:
                    o["touched"] = True
                if not o.get("touched") or cl < o["entry"]:
                    if stop0 and lo <= stop0:
                        o.update(status="cancelled", reason="ירדה מתחת לסטופ לפני אישור כניסה")
                        EV.append(f"⏭️ [{o['owner']}] בוטלה <b>{o['ticker']}</b> — ירדה מתחת לסטופ בלי היפוך")
                        break
                    continue
                px, same_bar = cl, True
            else:
                if not (lo <= o["entry"] if below else hi >= o["entry"]):
                    continue
                px, same_bar = (min(op, o["entry"]) if below else max(op, o["entry"])), False
            if stop0 and px <= stop0:  # נפתחה בפער מתחת לסטופ - העסקה כבר לא רלוונטית
                bad = "cancelled" if o["owner"] == "בוט" else "rejected"
                o.update(status=bad, reason="נפתחה בפער מתחת לסטופ - לא בוצעה")
                EV.append(f"⏭️ [{o['owner']}] לא בוצעה <b>{o['ticker']}</b> — פער מתחת לסטופ")
                break
            o.update(status="open", fill=round(px, 2), shares=round(o["amount"] / px, 4),
                     opened_at=stamp())
            EV.append(f"🎯 [{o['owner']}] נקנתה <b>{o['ticker']}</b> ב-${px:.2f} (${o['amount']:.0f})")
            if same_bar:
                continue  # מילוי בסגירת הנר - בודקים יציאה רק מהנר הבא
        if o.get("exit_after") and ts.timestamp() >= o["exit_after"]:  # מכירה בשוק בנר הבא
            close(o, op, o.get("exit_reason") or "יציאה")
            break
        stop = float(o.get("stop") or 0)
        if stop and lo <= stop:
            close(o, min(op, stop), "פגעה בסטופ לוס")
            break
        if o.get("target") and hi >= o["target"]:
            close(o, max(op, o["target"]), "הגיעה ליעד רווח")
            break
        if o.get("trail") and o.get("target") and hi >= o["fill"] + 0.5 * (o["target"] - o["fill"]):
            o["stop"] = max(stop, round(o["fill"] * 1.002, 2))  # סטופ לאיזון אחרי חצי דרך ליעד
    if len(b):
        o["last_ts"] = b.index[-1].timestamp()


def cash_of(orders, cap):
    realized = sum(o.get("pnl_dollar", 0) for o in orders if o["status"] == "closed")
    locked = sum(o["amount"] for o in orders if o["status"] in ("pending", "open"))
    return round(cap + realized - locked, 2)


def summarize(orders, cap, ev):
    for o in orders:
        apply_fee(o)
    unreal = 0.0
    for o in orders:
        if o["status"] == "open":
            p = price_of(o["ticker"], ev, o["fill"])
            o["last_price"] = round(p, 2)
            o["unrealized_dollar"] = round((p - o["fill"]) * o["shares"], 2)
            o["unrealized_pct"] = round((p / o["fill"] - 1) * 100, 2)
            unreal += o["unrealized_dollar"]
        elif o["status"] == "pending":
            o["last_price"] = round(price_of(o["ticker"], ev, o["entry"]), 2)
    closed = [o for o in orders if o["status"] == "closed"]
    realized = round(sum(o["pnl_dollar"] for o in closed), 2)
    equity = round(cap + realized + unreal, 2)
    wins = sum(1 for o in closed if o["result"] == "WIN")
    decided = sum(1 for o in closed if o["result"] in ("WIN", "LOSS"))  # עסקה באיזון לא נספרת
    return {"initial_capital": cap, "cash": cash_of(orders, cap), "realized_pnl": realized,
            "unrealized_pnl": round(unreal, 2), "total_equity": equity,
            "total_pnl": round(equity - cap, 2), "total_pnl_pct": round((equity / cap - 1) * 100, 2),
            "win_rate": round(wins / decided * 100, 1) if decided else 0.0,
            "open_count": sum(1 for o in orders if o["status"] == "open"),
            "pending_count": sum(1 for o in orders if o["status"] == "pending"),
            "closed_count": len(closed), "updated_at": stamp()}


def load_cfg():
    c = jload(CFG, {})
    return {"bot": {**DEF_BOT, **(c.get("bot") or {})}, "bot_long": {**DEF_LONG, **(c.get("bot_long") or {})},
            "watchlist": [str(t).strip().upper() for t in c.get("watchlist", []) if str(t).strip()],
            "profit_target_pct": c.get("profit_target_pct", 6)}


def pct_target(cfg):
    for raw in (os.getenv("INPUT_PROFIT_TARGET_PCT", "").strip(), str(cfg.get("profit_target_pct", ""))):
        try:
            v = float(raw)
            if 0.5 <= v <= 100:
                return v / 100
        except ValueError:
            pass
    return sc.DEFAULT_PROFIT_TARGET_PCT


def refresh_prices(results):
    """מעדכן מחיר עדכני לכל המניות ברשימה (גם לאלו שנסרקו בהרצה קודמת) בקריאה אחת."""
    tks = sorted({r["ticker"] for r in results})
    if not tks:
        return
    try:
        df = yf.download(tks, period="5d", interval="1d", progress=False, auto_adjust=True, group_by="ticker", threads=True)
    except Exception as ex:
        print(f"[prices] {ex}"); return
    for r in results:
        try:
            t = r["ticker"]
            if isinstance(df.columns, pd.MultiIndex):
                sub = df[t] if t in df.columns.get_level_values(0) else df.xs(t, axis=1, level=1)
            else:
                sub = df
            c = sub["Close"].dropna()
            if len(c) < 2:
                continue
            last, prev = float(c.iloc[-1]), float(c.iloc[-2])
            r["price"] = round(last, 2)
            r["changePct"] = round((last / prev - 1) * 100, 2)
            r["deltaToEntryPct"] = round((r["entry"] - last) / max(last, 0.01) * 100, 2)
            r["nearEntry"] = r.get("gateVerdict") in (OK, BRK) and abs(r["deltaToEntryPct"]) <= 2.0
            r["priceAt"] = stamp()
        except Exception:
            pass


def evaluate(tickers, tp):
    out = []
    for t in tickers:
        try:  # מניה אחת עם נתונים חסרים לא מפילה את כל ההרצה
            df, info, bench, news, sec = sc.fetch_market_bundle(t)
            if df is None:
                continue
            e66 = sc.run_66_checks_before_entry_exit(df, info, bench, news, sec, tp)
            out.append({"ticker": t, "news": news, "sec": sec, "sector": (info or {}).get("sector") or "",
                        **sc.compute_entry_exit_after_66_checks(e66, tp)})
        except Exception as ex:
            print(f"[skip] {t}: {ex}")
    return out


def market_regime():
    """שוק בריא: SPY מעל ממוצע 200 ומעל ממוצע 50, ו-VIX מתחת 25."""
    try:
        spy = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
        vix = yf.download("^VIX", period="1mo", interval="1d", progress=False, auto_adjust=True)
        for d in (spy, vix):
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
        c = spy["Close"].dropna()
        last, s50, s200 = float(c.iloc[-1]), float(c.rolling(50).mean().iloc[-1]), float(c.rolling(200).mean().iloc[-1])
        v = float(vix["Close"].dropna().iloc[-1])
        ok = last > s200 and last > s50 and v < 25
        return {"ok": ok, "spy": round(last, 2), "sma50": round(s50, 2), "sma200": round(s200, 2), "vix": round(v, 1),
                "text": "שוק בריא - הבוט רשאי לקנות" if ok else "שוק חלש - הבוט לא פותח עסקאות חדשות"}
    except Exception as ex:
        print(f"[regime] {ex}")
        return {"ok": True, "text": "לא ניתן לבדוק מצב שוק"}


_DAILY, LIVE_PX = {}, {}


def completed_daily(tks):
    """נרות יומיים סגורים בלבד (היום נכלל רק אחרי סגירת המסחר בניו יורק). נשמר בזיכרון להרצה."""
    key = tuple(sorted(set(tks)))
    if key in _DAILY:
        return _DAILY[key]
    allt = list(dict.fromkeys(tks + ["SPY"]))
    frames = []
    for i in range(0, len(allt), 100):  # במנות של 100 - יציב גם ל-500 מניות
        part = allt[i:i + 100]
        for attempt in range(3):
            try:
                frames.append((part, yf.download(part, period="2y", interval="1d", auto_adjust=True,
                                                 group_by="ticker", progress=False, threads=True)))
                break
            except Exception as ex:
                print(f"[daily] {ex}"); time.sleep(5 * (attempt + 1))
    if not frames:
        return {}
    now = pd.Timestamp.now(tz="America/New_York")
    last_ok = now.date() if (now.weekday() < 5 and now.hour >= 16) else (now - pd.Timedelta(days=1)).date()
    out = {}
    for part, df in frames:
      for t in part:
        try:
            d = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            d = d.dropna(subset=["Open", "High", "Low", "Close"])
            if len(d):
                LIVE_PX[t] = float(d["Close"].iloc[-1])  # המחיר העדכני (כולל היום אם המסחר פתוח)
            d = d[[x.date() <= last_ok for x in d.index]]
            if len(d) > 210:
                out[t] = d
        except Exception:
            pass
    _DAILY[key] = out
    return out


def sp500_list():
    """רשימת S&P 500 - נשמרת בקובץ ומתעדכנת פעם בשבוע. אם ההורדה נכשלת: הרשימה השמורה."""
    saved = jload(SP500_FILE, {})
    if saved.get("tickers") and time.time() - saved.get("ts", 0) < 7 * 86400:
        return saved["tickers"]
    import io, requests
    srcs = ["https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"]
    for u in srcs:
        try:
            r = requests.get(u, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text)) if u.endswith(".csv") else pd.read_html(io.StringIO(r.text))[0]
            tks = list(dict.fromkeys(str(t).strip().upper().replace(".", "-") for t in df["Symbol"].dropna()))
            if len(tks) > 400:
                jsave(SP500_FILE, {"ts": time.time(), "updatedAt": stamp(), "tickers": tks})
                return tks
        except Exception as ex:
            print(f"[sp500] {u}: {ex}")
    return saved.get("tickers") or []


def universe(cfg):
    base = sc.BASE_UNIVERSE
    if cfg["bot"].get("universe", "sp500") == "sp500":
        base = sp500_list() or sc.BASE_UNIVERSE
    return list(dict.fromkeys(base + cfg["watchlist"] + sc.get_watchlist_tickers()))


def _held():
    return {o["ticker"] for o in jload(BOT, {}).get("orders", []) if o.get("status") in ("pending", "open")}


def rsi2_scan(cfg, tickers=None):
    """מצב כל מניה לפי כללי הבוט. הדירוג (30% החזקות) תמיד מול כל הרשימה."""
    uni = universe(cfg)
    tks = list(dict.fromkeys(uni + (tickers or [])))
    data = completed_daily(tks)
    if "SPY" not in data:
        return []
    spy = data["SPY"]["Close"]
    enr = {t: R2.enrich(data[t], spy) for t in tks if t in data}
    rank = pd.DataFrame({t: enr[t]["ret"] for t in uni if t in enr}).rank(axis=1, pct=True).iloc[-1]
    mode = cfg["bot"].get("rs_filter", "spy")
    out = []
    for t in (tickers or uni):
        if t not in enr:
            continue
        rk = rank.get(t)
        if rk is None or np.isnan(rk):  # מניה מחוץ לרשימה: מדרגים אותה מול הרשימה
            r = enr[t]["ret"].iloc[-1]
            rk = float((rank.index.map(lambda x: enr[x]["ret"].iloc[-1]) < r).mean()) if not np.isnan(r) else None
        try:
            out.append(R2.snapshot(t, enr[t], data[t]["Close"], rk, mode, LIVE_PX.get(t)))
        except Exception as ex:
            print(f"[rsi2 scan] {t}: {ex}")
    if not tickers and len(out) > 150:  # רשימה גדולה: שומרים רק מניות רלוונטיות (+ מעקב ומניות עם פוזיציה)
        keep = set(cfg["watchlist"]) | set(sc.get_watchlist_tickers()) | _held()
        out = [x for x in out if x["code"] in ("signal", "near", "wait") or x["ticker"] in keep]
    order = {"signal": 0, "near": 1, "wait": 2, "weak": 3, "trend": 4}
    out.sort(key=lambda x: (order.get(x["code"], 9), -(x["distPct"] if x["distPct"] is not None else -99)))
    return out


def rsi2_step(cfg, b, st, orders, cap, regime):
    if not b.get("rsi2_stop"):  # בלי סטופ: יוצאים רק בהתאוששות מעל ממוצע 5 או אחרי 10 ימים
        for o in orders:
            if o.get("strategy") == "rsi2" and o["status"] in ("pending", "open"):
                o["stop"], o["atr_stop"] = 0, 0
    tks = universe(cfg)
    data = completed_daily(tks)
    if "SPY" not in data:
        return
    spy = data["SPY"]["Close"]
    enr = {t: R2.enrich(data[t], spy) for t in tks if t in data}
    if not enr:
        return
    rank = pd.DataFrame({t: e["ret"] for t, e in enr.items()}).rank(axis=1, pct=True)
    now = time.time()
    # יציאות: נבדקות על הנר היומי האחרון שנסגר; המכירה מתבצעת בנר הבא
    for o in orders:
        if o.get("strategy") != "rsi2" or o["status"] != "open" or o.get("exit_after") or o["ticker"] not in enr:
            continue
        e = enr[o["ticker"]]
        fill_day = pd.Timestamp(o.get("opened_ts", now), unit="s", tz="UTC").tz_convert("America/New_York").date()
        held = e[[x.date() >= fill_day for x in e.index]]
        if not len(held):
            continue
        last = held.iloc[-1]
        if R2.exit_signal(last["close"], last["s5"], len(held)):
            o["exit_after"] = now
            o["exit_reason"] = "התאוששה מעל ממוצע 5" if last["close"] > last["s5"] else f"עברו {R2.MAX_HOLD} ימי מסחר"
    # כניסות
    if not b["enabled"] or (b.get("rsi2_market_filter") and not regime["ok"]):
        return
    live = [o for o in orders if o["status"] in ("pending", "open")]
    active = {o["ticker"] for o in live}
    done = set(st.setdefault("rsi2_done", []))
    recent_loss = {o["ticker"] for o in orders if o["status"] == "closed" and o.get("result") == "LOSS"
                   and now - o.get("closed_ts", 0) < 5 * 86400}
    mode = b.get("rs_filter", "spy")
    cands = []
    for t, e in enr.items():
        last, day = e.iloc[-1], str(e.index[-1].date())
        rk = rank[t].iloc[-1] if t in rank else None
        if t in active or t in recent_loss or f"{t}|{day}" in done or np.isnan(last["atr"]):
            continue
        if R2.entry_signal(last["close"], last["s200"], last["r2"], last["rs"], rk, mode):
            cands.append((last["rs"] if not np.isnan(last["rs"]) else -9, t, last, day))
    cands.sort(key=lambda x: -x[0])  # החזקות ביותר קודם
    per = round(cap * b["per_trade_pct"] / 100, 2)
    for rs, t, last, day in cands:
        if len(active) >= b["max_positions"]:
            break
        amt = min(per, cash_of(orders, cap))
        if amt < 100:
            break
        orders.append({"id": st["next_id"], "owner": "בוט", "ticker": t, "status": "pending", "type": "mkt",
                       "strategy": "rsi2", "side": "market", "entry": round(float(last["close"]), 2), "target": None,
                       "stop": 0, "atr_stop": round(R2.ATR_STOP * float(last["atr"]), 2) if b.get("rsi2_stop") else 0,
                       "amount": round(amt, 2),
                       "created_ts": now, "trail": False, "created_at": stamp(), "signal_day": day,
                       "rsi2": round(float(last["r2"]), 1), "rs": round(float(rs) * 100, 1),
                       "gap_up_max": b.get("gap_up_max", 0.03)})
        st["next_id"] += 1
        active.add(t)
        done.add(f"{t}|{day}")
        EV.append(f"📌 [בוט] <b>{t}</b> איתות תיקון במגמה (RSI2 {last['r2']:.1f}) — קנייה בפתיחת הנר הבא")
    st["rsi2_done"] = sorted(done)[-500:]


def bot_step(cfg, ev, evaluated):
    b = cfg["bot"]
    st = jload(BOT, {})
    if "orders" not in st or st.get("reset_id") != b["reset_id"]:  # איפוס / מעבר מפורמט ישן
        st = {"initial_capital": float(b["initial_capital"]), "orders": [], "next_id": 1,
              "done_actions": [], "reset_id": b["reset_id"]}
    cap, orders = float(st["initial_capital"]), st["orders"]

    for a in b.get("actions", []):  # הסרה/ביטול שהוגדרו מהאתר
        if a.get("id") in st["done_actions"]:
            continue
        st["done_actions"].append(a.get("id"))
        for o in orders:
            if o["ticker"] == str(a.get("ticker", "")).upper():
                if o["status"] == "open":
                    close(o, price_of(o["ticker"], ev, o["fill"]), "הוסרה ידנית")
                elif o["status"] == "pending":
                    o["status"] = "cancelled"

    for o in orders:
        if o.get("type") == "mkt" and o["status"] == "pending" and "gap_up_max" not in o:
            o["gap_up_max"] = b.get("gap_up_max", 0.03)  # חל גם על פקודות שהוצבו לפני העדכון
        advance(o)
        if o["status"] == "pending" and time.time() - o["created_ts"] > b["order_ttl_days"] * 86400:
            o["status"] = "cancelled"  # פקודה שלא הגיעה לשער - משחררת מזומן
        e = ev.get(o["ticker"])
        if o["status"] == "pending" and e and o.get("strategy") != "rsi2" and e["gateVerdict"] not in (OK, BRK):
            o["status"] = "cancelled"  # התנאים השתנו מאז שהפקודה הוצבה
            EV.append(f"⏭️ [בוט] בוטלה פקודה ב-<b>{o['ticker']}</b> — כבר לא עומדת בתנאים")
    orders[:] = [o for o in orders if o["status"] != "cancelled"]

    regime = market_regime()
    st["market"] = regime
    if b.get("strategy", "rsi2") == "rsi2":
        rsi2_step(cfg, b, st, orders, cap, regime)
        if not b.get("rsi2_market_filter") and not regime.get("ok", True):
            st["market"] = {**regime, "text": "שוק חלש — לפי בדיקת העבר זה לא עוצר את אסטרטגיית התיקון במגמה"}
        regime = {"ok": False}  # לא להפעיל גם את מנוע 66 הבדיקות
    elif not b.get("market_filter", True):
        regime = {"ok": True}
    recent_stop = {o["ticker"] for o in orders if o["status"] == "closed" and o.get("result") == "LOSS"
                   and time.time() - o.get("closed_ts", 0) < 5 * 86400}
    if b["enabled"] and regime["ok"]:
        live = [o for o in orders if o["status"] in ("pending", "open")]
        active = {o["ticker"] for o in live}
        sectors = {}
        for o in live:
            sectors[o.get("sector", "")] = sectors.get(o.get("sector", ""), 0) + 1
        cands = [e for e in evaluated if e["gateVerdict"] in (OK, BRK)
                 and e["weightedScore"] >= b["min_score"] and e["ticker"] not in active
                 and e["ticker"] not in recent_stop]
        cands.sort(key=lambda e: (abs(e["deltaToEntryPct"]) > 3, -e["weightedScore"]))  # קרובות לשער קודם
        per = round(cap * b["per_trade_pct"] / 100, 2)
        for e in cands:
            if len(active) >= b["max_positions"]:
                break
            sec_ = e.get("sector", "")
            if sec_ and sectors.get(sec_, 0) >= b.get("max_per_sector", 2):
                continue  # לא שמים יותר מדי ביצים באותו סקטור
            amt = min(per, cash_of(orders, cap))
            if amt < 100:
                break
            above = e["entry"] > e["price"] * 1.001
            orders.append({"id": st["next_id"], "owner": "בוט", "ticker": e["ticker"], "status": "pending",
                           "side": "above" if above else "below", "entry": e["entry"],
                           "target": e["targetPrice"], "stop": e["stopLoss"], "amount": round(amt, 2),
                           "created_ts": time.time(), "trail": True, "score": e["weightedScore"],
                           "created_at": stamp(), "sector": sec_, "confirm": bool(b.get("confirm_entry", True))})
            sectors[sec_] = sectors.get(sec_, 0) + 1
            st["next_id"] += 1
            active.add(e["ticker"])
            EV.append(f"📌 [בוט] <b>{e['ticker']}</b> ממתינה לשער ${e['entry']:.2f} (עכשיו ${e['price']:.2f}) | יעד ${e['targetPrice']:.2f}")

    done = [o for o in orders if o["status"] == "closed"][-200:]
    st["orders"] = [o for o in orders if o["status"] != "closed"] + done
    st["summary"] = summarize(st["orders"], cap, ev)
    jsave(BOT, st)


def long_step(cfg, ev):
    """בוט מגמה ארוכה: קונה בצלב הזהב (ממוצע 50 חוצה למעלה את ממוצע 200) ומוכר בצלב המוות.
    בבדיקת עבר של 5 שנים על S&P 500: כ-24% בשנה, ירידה מקסימלית כ-23% (עם הטיה לטובה כי הרשימה של היום)."""
    b = cfg["bot_long"]
    st = jload(BOT_LONG, {})
    if "orders" not in st or st.get("reset_id") != b["reset_id"]:
        st = {"initial_capital": float(b["initial_capital"]), "orders": [], "next_id": 1,
              "done_actions": [], "reset_id": b["reset_id"], "done": []}
    cap, orders = float(st["initial_capital"]), st["orders"]
    for a in b.get("actions", []):
        if a.get("id") in st["done_actions"]:
            continue
        st["done_actions"].append(a.get("id"))
        for o in orders:
            if o["ticker"] == str(a.get("ticker", "")).upper():
                if o["status"] == "open":
                    close(o, price_of(o["ticker"], ev, o["fill"]), "הוסרה ידנית")
                elif o["status"] == "pending":
                    o["status"] = "cancelled"
    for o in orders:
        advance(o)
        if o["status"] == "pending" and time.time() - o["created_ts"] > 3 * 86400:
            o["status"] = "cancelled"
    orders[:] = [o for o in orders if o["status"] != "cancelled"]

    tks = universe(cfg)
    data = completed_daily(tks)  # אותם נתונים כמו הבוט הראשון (נשמרים בזיכרון, בלי הורדה נוספת)
    if "SPY" in data:
        now = time.time()
        sm = {}
        for t in tks:
            if t in data:
                c = data[t]["Close"]
                sm[t] = (c, c.rolling(50).mean(), c.rolling(200).mean())
        # יציאה: צלב המוות על נר יומי סגור, או אחרי מקסימום ימי החזקה. מכירה בנר הבא
        for o in orders:
            if o["status"] != "open" or o.get("exit_after") or o["ticker"] not in sm:
                continue
            c, s50, s200 = sm[o["ticker"]]
            fill_day = pd.Timestamp(o.get("opened_ts", now), unit="s", tz="UTC").tz_convert("America/New_York").date()
            held = sum(1 for x in c.index if x.date() >= fill_day)
            if s50.iloc[-1] < s200.iloc[-1]:
                o["exit_after"], o["exit_reason"] = now, "צלב המוות: ממוצע 50 ירד מתחת לממוצע 200"
            elif held >= b.get("max_hold_days", 250):
                o["exit_after"], o["exit_reason"] = now, "עברה שנה של החזקה"
        # כניסה: צלב זהב באחד משני הנרות הסגורים האחרונים (אם הרצה אחת התפספסה)
        if b["enabled"]:
            ret = pd.Series({t: float(v[0].iloc[-1] / v[0].iloc[-127] - 1) for t, v in sm.items() if len(v[0]) > 130})
            rank = ret.rank(pct=True)
            active = {o["ticker"] for o in orders if o["status"] in ("pending", "open")}
            done = set(st.setdefault("done", []))
            cands = []
            for t, (c, s50, s200) in sm.items():
                if len(c) < 205 or t in active:
                    continue
                for k in (-1, -2):
                    day = str(c.index[k].date())
                    if s50.iloc[k] > s200.iloc[k] and s50.iloc[k - 1] <= s200.iloc[k - 1] and s50.iloc[-1] > s200.iloc[-1]:
                        if f"{t}|{day}" not in done:
                            cands.append((float(rank.get(t, 0) or 0), t, float(c.iloc[-1]), day))
                        break
            cands.sort(key=lambda x: -x[0])  # החזקות ביותר בחצי השנה האחרונה קודם, כמו בבדיקת העבר
            per = round(cap * b["per_trade_pct"] / 100, 2)
            for rk, t, px, day in cands:
                done.add(f"{t}|{day}")
                if len(active) >= b["max_positions"]:
                    continue
                amt = min(per, cash_of(orders, cap))
                if amt < 100:
                    continue
                orders.append({"id": st["next_id"], "owner": LONG_OWNER, "ticker": t, "status": "pending", "type": "mkt",
                               "strategy": "golden", "side": "market", "entry": round(px, 2), "target": None, "stop": 0,
                               "amount": round(amt, 2), "created_ts": now, "trail": False, "created_at": stamp(),
                               "signal_day": day, "rank": round(rk * 100)})
                st["next_id"] += 1
                active.add(t)
                EV.append(f"📌 [{LONG_OWNER}] <b>{t}</b> צלב הזהב — קנייה בפתיחת הנר הבא")
            st["done"] = sorted(done)[-1000:]
    done_o = [o for o in orders if o["status"] == "closed"][-200:]
    st["orders"] = [o for o in orders if o["status"] != "closed"] + done_o
    st["summary"] = summarize(st["orders"], cap, ev)
    st["strategy"] = "צלב הזהב: קנייה כשממוצע 50 חוצה למעלה את ממוצע 200, מכירה כשהוא חוצה למטה"
    jsave(BOT_LONG, st)


def manual_step(ev):
    mo = jload(MORD, {"capital": 10000, "orders": []})
    ms = jload(MST, {"orders": {}})
    cap, rt = float(mo.get("capital", 10000)), ms["orders"]

    for it in mo["orders"]:
        k, t = str(it["id"]), str(it["ticker"]).upper()
        r = rt.get(k)
        if it.get("cancel"):
            if r and r["status"] == "pending":
                r["status"] = "cancelled"
            continue
        if not r:
            fb = float(it["entry"])
            ts = float(it.get("created_ts") or time.time())
            above = float(it["entry"]) > price_at(t, ts, ev, fb) * 1.0005
            r = rt[k] = {"id": it["id"], "owner": "ידני", "ticker": t, "status": "pending",
                         "side": "above" if above else "below", "entry": float(it["entry"]),
                         "amount": float(it["amount"]), "created_ts": ts, "created_at": stamp()}
            if float(it["amount"]) > cash_of(list(rt.values()), cap) + float(it["amount"]):
                r.update(status="rejected", reason="אין מספיק מזומן")
        if r["status"] in ("pending", "open"):
            r["target"] = float(it["target"])
            r["stop"] = float(it["stop"]) if it.get("stop") else 0
    for it in mo["orders"]:
        r = rt.get(str(it["id"]))
        if not r or r["status"] not in ("pending", "open"):
            continue
        advance(r)
        if r["status"] == "open" and it.get("sell_now"):
            close(r, price_of(r["ticker"], ev, r["fill"]), "מכירה ידנית")
    ms["orders"] = {k: v for k, v in rt.items() if v["status"] != "cancelled"}
    ms["summary"] = summarize(list(ms["orders"].values()), cap, ev)
    jsave(MST, ms)


def main():
    cfg = load_cfg()
    tp = pct_target(cfg)
    manual = [t.strip().upper() for t in os.getenv("INPUT_TICKERS", "").split(",") if t.strip()]
    if manual:  # סריקה ידנית לפי יעד הרווח שהוגדר - קובץ נפרד, לא דורס את הסורק האוטומטי
        manual = list(dict.fromkeys(manual))
        try:
            rs2 = rsi2_scan(cfg, manual)
        except Exception as ex:
            print(f"[rsi2 manual] {ex}"); rs2 = []
        res = sorted(evaluate(manual, tp), key=lambda x: -x["weightedScore"])
        jsave(MSCAN, {"updatedAt": stamp(), "targetPct": round(tp * 100, 1), "rsi2": rs2, "results": res})
        return

    botst, mord, mst = jload(BOT, {}), jload(MORD, {"orders": []}), jload(MST, {"orders": {}})
    act = {o["ticker"] for o in botst.get("orders", []) if o.get("status") in ("pending", "open")}
    for it in mord["orders"]:
        r = mst["orders"].get(str(it["id"]))
        if not it.get("cancel") and not (r and r["status"] in ("closed", "rejected", "cancelled")):
            act.add(str(it["ticker"]).upper())

    watch = list(dict.fromkeys(cfg["watchlist"] + sc.get_watchlist_tickers()))
    batch, _ = sc.get_scan_tickers(watch)
    evaluated = evaluate(list(dict.fromkeys(batch + sorted(act))), tp)  # תמיד כולל מניות עם פוזיציה/פקודה
    ev = {e["ticker"]: e for e in evaluated}

    old = jload(SCAN, {}).get("results", [])
    prev_near = {r["ticker"] for r in old if r.get("nearEntry")}
    now = time.time()
    merged = {r["ticker"]: r for r in old if now - r.get("scannedTs", 0) < 8 * 3600}  # מצטבר 8 שעות
    for e in evaluated:
        e["scannedTs"], e["scannedAt"] = now, stamp()
        e["nearEntry"] = e["gateVerdict"] in (OK, BRK) and abs(e["deltaToEntryPct"]) <= 2.0
        merged[e["ticker"]] = e
    results = sorted(merged.values(), key=lambda x: -x["weightedScore"])
    refresh_prices(results)
    old_scan = jload(SCAN, {})
    try:
        rs2 = rsi2_scan(cfg)
    except Exception as ex:
        print(f"[rsi2 scan] {ex}"); rs2 = old_scan.get("rsi2", [])
    prev_sig = {f"{x['ticker']}|{x['day']}" for x in old_scan.get("rsi2", []) if x.get("signal")}
    jsave(SCAN, {"updatedAt": stamp(), "targetPct": round(tp * 100, 1), "mode": "auto",
                 "scannedCount": len(results), "results": results, "rsi2": rs2,
                 "rsFilter": cfg["bot"].get("rs_filter", "spy"), "universe": cfg["bot"].get("universe", "sp500"),
                 "universeCount": len(universe(cfg))})

    import traceback
    for name, fn in (("bot", lambda: bot_step(cfg, ev, evaluated)), ("long", lambda: long_step(cfg, ev)),
                     ("manual", lambda: manual_step(ev))):
        try:
            fn()
        except Exception:
            print(f"[error] {name} step failed:"); traceback.print_exc()

    sig_new = [x for x in rs2 if x["signal"] and f"{x['ticker']}|{x['day']}" not in prev_sig]
    if EV or sig_new:
        lines = ["<b>עדכון תיקים</b>"] + EV[:10]
        lines += [f"🔔 איתות קנייה: <b>{x['ticker']}</b> ${x['close']:.2f} | RSI2 {x['rsi2']:.1f} | "
                  f"יציאה מעל ${x['exitAbove']:.2f}"
                  + (f" | סטופ ${x['stop']:.2f}" if cfg["bot"].get("rsi2_stop") else " | בלי סטופ, עד 10 ימים")
                  for x in sig_new[:6]]
        try:
            sc.send_telegram_message("\n".join(lines))
        except Exception as ex:
            print(f"[telegram] {ex}")


if __name__ == "__main__":
    main()
