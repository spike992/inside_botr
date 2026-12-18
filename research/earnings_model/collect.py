"""Collect earnings events for S&P 500 + S&P 400 stocks and compute point-in-time features and labels.

    python collect.py                      # whole universe, last 4 years (cached; safe to re-run / resume)
    python collect.py --limit 40           # a random sample of 40 tickers (seed 7) to try it out
    python collect.py --tickers AAPL,JPM   # specific tickers
    python collect.py --refresh            # re-download instead of using the cache

Every feature is computed only from data public before the entry: the regular close (16:00 ET) of the
last trading day before the report (AMC on D -> close of D; BMO on D -> close of the trading day before
D). Each feature group carries the timestamp of the newest input it used, and the run fails if any of
them is not strictly before the entry (common.check_no_lookahead). Labels: stock return minus SPY return
from the entry close to the close +1 / +3 / +5 trading days later (total return, Adj Close).

Sources: Wikipedia (index members + GICS sector), yfinance (earnings dates/estimates, daily prices),
SEC XBRL company facts via vendor/day_trader/facts.py (SEC_USER_AGENT), Finnhub (optional, FINNHUB_KEY:
only to fill in a missing BMO/AMC time). Everything is cached under data/; skipped events go to
data/skipped.csv with the reason.
"""
import argparse
import io
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

import common as C
from common import DATA, TZ, HORIZONS, LABELS, EXIT_TS, safe_float, et_close_ts

try:
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env")
except ImportError:
    pass
import os
import socket
import yfinance as yf
from vendor.day_trader import facts as dt_facts

# Some ISP resolvers fail on data.sec.gov (a CNAME of www.sec.gov.edgekey.net). If the normal lookup
# fails, resolve the CNAME target instead; the request still goes to https://data.sec.gov (same TLS name).
_getaddrinfo = socket.getaddrinfo


def _gai_with_sec_fallback(host, *a, **k):
    try:
        return _getaddrinfo(host, *a, **k)
    except socket.gaierror:
        if host == "data.sec.gov":
            return _getaddrinfo("www.sec.gov.edgekey.net", *a, **k)
        raise


socket.getaddrinfo = _gai_with_sec_fallback

WIKI = {"sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"}
WEB_UA = "Mozilla/5.0 (compatible; earnings-research-script)"
PEER_WINDOW_DAYS = 45            # "same season": same-sector reports in the 45 days before the entry
HIST_N = 8                       # previous quarters for beat rate / surprise / reactions
MIN_HIST = 4                     # fewer previous reports -> those features are left empty
XBRL_MAX_AGE_DAYS = 200          # latest XBRL quarter older than this at entry -> empty
SEC_KEEP = sorted({c for cs in dt_facts.CONCEPTS.values() for c in cs})

skipped, _skip_lock = [], threading.Lock()


def skip(ticker, reason, report_date=None):
    with _skip_lock:
        skipped.append({"ticker": ticker, "report_date": report_date, "reason": reason})


def retry(fn, what, tries=3):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:                          # Yahoo throttles: back off and try again
            if k == tries - 1:
                raise RuntimeError(f"{what}: {e!r}")
            time.sleep(5 * (k + 1) ** 2)


# ------------------------------------------------------------------ universe
def universe(refresh=False):
    path = DATA / "universe.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    rows = []
    for idx, url in WIKI.items():
        html = requests.get(url, headers={"User-Agent": WEB_UA}, timeout=30).text
        for t in pd.read_html(io.StringIO(html)):
            sym = next((c for c in t.columns if str(c).lower() in ("symbol", "ticker symbol", "ticker")), None)
            sec = next((c for c in t.columns if "sector" in str(c).lower()), None)
            if sym is not None and sec is not None and len(t) > 100:
                for _, r in t.iterrows():
                    rows.append({"ticker": str(r[sym]).strip().upper().replace(".", "-"),
                                 "sector": str(r[sec]).strip(), "index": idx})
                break
        else:
            raise RuntimeError(f"no constituents table found at {url}")
    df = pd.DataFrame(rows).drop_duplicates("ticker")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"universe: {len(df)} tickers ({df['index'].value_counts().to_dict()}) -> {path}")
    return df


# ------------------------------------------------------------------ yfinance
def prices(sym, start, refresh=False):
    path = DATA / "prices" / f"{sym}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    h = retry(lambda: yf.Ticker(sym).history(start=start, auto_adjust=False, actions=True), f"{sym} prices")
    if h is None or h.empty:
        raise RuntimeError(f"{sym}: no price history")
    h.index = h.index.tz_localize(None).normalize()
    h = h[["Close", "Adj Close", "Volume", "Stock Splits"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(path)
    return h


def earnings_dates(sym, refresh=False):
    """[{ts (ISO with offset), eps_est, eps_act, surprise}] from yfinance, cached."""
    path = DATA / "earnings" / f"{sym}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    df = retry(lambda: yf.Ticker(sym).get_earnings_dates(limit=40), f"{sym} earnings dates")
    rows = []
    if df is not None:
        for ts, r in df.iterrows():
            rows.append({"ts": pd.Timestamp(ts).tz_convert(TZ).isoformat(), "eps_est": safe_float(r.get("EPS Estimate")),
                         "eps_act": safe_float(r.get("Reported EPS")), "surprise": safe_float(r.get("Surprise(%)"))})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def finnhub_timing(sym, start, refresh=False):
    """{YYYY-MM-DD: 'bmo'|'amc'|'dmh'} from Finnhub (only when FINNHUB_KEY is set), cached."""
    key = os.getenv("FINNHUB_KEY")
    if not key:
        return {}
    path = DATA / "finnhub" / f"{sym}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    out = {}
    try:
        r = requests.get("https://finnhub.io/api/v1/calendar/earnings", timeout=20,
                         params={"symbol": sym.replace("-", "."), "from": start, "to": pd.Timestamp.now().date().isoformat(),
                                 "token": key})
        r.raise_for_status()
        for e in r.json().get("earningsCalendar") or []:
            if e.get("date") and e.get("hour") in ("bmo", "amc", "dmh"):
                out[e["date"]] = e["hour"]
        time.sleep(1.1)                               # free tier: 60 calls/minute
    except Exception as e:
        print(f"finnhub {sym}: {e!r}")
        return {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


# ------------------------------------------------------------------ SEC XBRL (vendor/day_trader/facts.py)
_sec_lock = threading.Lock()
_fetcher = None


def sec_fetcher():
    global _fetcher
    if _fetcher is None:
        ua = dt_facts.user_agent(os.getenv("SEC_USER_AGENT"), None)
        _fetcher = dt_facts.Fetcher(ua, pause=0.125) if ua else False     # <= 8 requests/s
    return _fetcher


def sec_ciks():
    path = DATA / "sec" / "company_tickers.json"
    if path.exists():
        return {k: tuple(v) for k, v in json.loads(path.read_text()).items()}
    f = sec_fetcher()
    if not f:
        return {}
    with _sec_lock:
        m = dt_facts.ticker_ciks(f)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m))
    return m


def sec_facts(cik, refresh=False):
    """Company facts reduced to the concepts facts.py reads + dei shares outstanding, cached."""
    path = DATA / "sec" / f"CIK{cik}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    f = sec_fetcher()
    with _sec_lock:
        cf = f.json(dt_facts.FACTS_URL % cik, None)
    gaap = cf.get("facts", {}).get("us-gaap", {})
    red = {"entityName": cf.get("entityName"), "cik": cf.get("cik"),
           "facts": {"us-gaap": {k: gaap[k] for k in SEC_KEEP if k in gaap},
                     "dei": {k: v for k, v in cf.get("facts", {}).get("dei", {}).items()
                             if k == "EntityCommonStockSharesOutstanding"}}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(red))
    return red


def _pit(cf, day):
    """Point-in-time copy: only facts FILED before `day` (YYYY-MM-DD), so later restatements can't leak."""
    out = {"facts": {"us-gaap": {}}, "entityName": cf.get("entityName"), "cik": cf.get("cik")}
    newest = ""
    for concept, node in cf["facts"]["us-gaap"].items():
        units = {}
        for unit, rows in node.get("units", {}).items():
            keep = [r for r in rows if r.get("filed", "9999") < day]
            if keep:
                units[unit] = keep
                newest = max(newest, max(r["filed"] for r in keep))
        if units:
            out["facts"]["us-gaap"][concept] = {"units": units}
    return out, newest


def xbrl_features(cf, entry_day):
    """(rev_yoy, eps_yoy, ts) from the latest quarter facts.py can build out of filings before entry_day."""
    if not cf:
        return np.nan, np.nan, np.nan
    sub, newest = _pit(cf, entry_day.isoformat())
    try:
        row = dt_facts.analyse(sub, quarters=1)["rows"][0]
    except (dt_facts.FactsError, IndexError, KeyError, ValueError):
        return np.nan, np.nan, np.nan
    if (pd.Timestamp(entry_day) - pd.Timestamp(row["end"])).days > XBRL_MAX_AGE_DAYS:
        return np.nan, np.nan, np.nan
    ts = pd.Timestamp(f"{newest} 23:59:59", tz=TZ).timestamp()      # end of the newest filing day used
    return safe_float(row.get("revenue_yoy")), safe_float(row.get("eps_yoy")), ts


def shares_outstanding(cf, entry_day):
    """(shares, ts): dei:EntityCommonStockSharesOutstanding from the newest filing before entry_day."""
    rows = (((cf or {}).get("facts", {}).get("dei", {}).get("EntityCommonStockSharesOutstanding") or {})
            .get("units", {}).get("shares") or [])
    day = entry_day.isoformat()
    ok = [r for r in rows if r.get("filed", "9999") < day and r.get("val")]
    if not ok:
        return np.nan, np.nan
    best = max(ok, key=lambda r: (r.get("filed"), r.get("end", "")))
    # several share classes can be reported for the same date: add them up
    total = sum(r["val"] for r in ok if r.get("filed") == best["filed"] and r.get("end") == best.get("end"))
    return float(total), pd.Timestamp(f"{best['filed']} 23:59:59", tz=TZ).timestamp()


# ------------------------------------------------------------------ events
def timing_of(ts):
    m = ts.hour * 60 + ts.minute
    if m == 0:
        return None                     # date only: time unknown
    if m < 9 * 60 + 30:
        return "bmo"
    return "amc" if m >= 16 * 60 else "dmh"


def known_ts(ts, timing):
    """When the report was public, conservatively: BMO -> its time (or 09:30); AMC -> just after 16:00."""
    d = ts.normalize()
    if timing == "bmo":
        return (d + pd.Timedelta(hours=9, minutes=30)).timestamp()
    return max(ts, d + pd.Timedelta(hours=16, minutes=1)).timestamp()


def ticker_events(sym, sector, px, spy, rows, fh_timing, cf):
    """All events of one ticker with own-history, price, size and XBRL features + labels."""
    days = spy.index                                         # trading days (SPY's calendar)
    p = px.reindex(days)
    adj, close, vol, splits = p["Adj Close"], p["Close"], p["Volume"], px["Stock Splits"]
    s_adj = spy["Adj Close"]
    ret = adj.pct_change(fill_method=None)
    sp = splits[splits > 0]                                  # yfinance Close is split-adjusted: undo it
    now = pd.Timestamp.now(tz=TZ)
    evs = []
    for r in sorted(rows, key=lambda r: r["ts"]):
        ts = pd.Timestamp(r["ts"]).tz_convert(TZ)
        rdate = ts.tz_localize(None).normalize()
        if ts > now or rdate < days[0] + pd.Timedelta(days=40):
            continue                                         # not reported yet / before the price history
        if np.isnan(r["eps_act"]):
            skip(sym, "no reported EPS", rdate.date()); continue
        timing = timing_of(ts) or fh_timing.get(str(rdate.date()))
        if timing not in ("bmo", "amc"):
            skip(sym, f"report timing {timing or 'unknown'} (need BMO/AMC)", rdate.date()); continue
        if timing == "amc":
            if rdate not in days:
                skip(sym, "AMC report on a non-trading day", rdate.date()); continue
            i = days.get_loc(rdate)
        else:
            i = days.searchsorted(rdate) - 1
        if i < 21 or np.isnan(adj.iloc[i]):
            skip(sym, "no price at entry / too little history before it", rdate.date()); continue
        entry_day = days[i]
        kts = known_ts(ts, timing)
        e = {"ticker": sym, "sector": sector, "report_date": rdate.date().isoformat(), "timing": timing,
             "entry_date": entry_day.date().isoformat(), "ts_report": kts, "ts_entry": et_close_ts(entry_day),
             "eps_est": r["eps_est"], "eps_act": r["eps_act"],
             "post_surprise": r["surprise"],                 # the event's own surprise: NOT a feature
             "beat": float(r["eps_act"] > r["eps_est"]) if not np.isnan(r["eps_est"]) else np.nan}
        # labels: excess total return from the entry close to +h trading-day closes
        for h in HORIZONS:
            j = i + h
            if j < len(days) and not np.isnan(adj.iloc[j]):
                e[LABELS[h]] = (adj.iloc[j] / adj.iloc[i] - 1) - (s_adj.iloc[j] / s_adj.iloc[i] - 1)
                e[EXIT_TS[h]] = et_close_ts(days[j])
            else:
                e[LABELS[h]], e[EXIT_TS[h]] = np.nan, np.nan
        # price features: up to the close BEFORE the entry day (strictly earlier than the entry)
        k = i - 1
        e["ts_px"] = et_close_ts(days[k])
        e["ret_5d_vs_spy"] = (adj.iloc[k] / adj.iloc[k - 5] - 1) - (s_adj.iloc[k] / s_adj.iloc[k - 5] - 1)
        e["ret_20d_vs_spy"] = (adj.iloc[k] / adj.iloc[k - 20] - 1) - (s_adj.iloc[k] / s_adj.iloc[k - 20] - 1)
        e["vol_20d"] = ret.iloc[k - 19:k + 1].std()
        dv = (close * vol).iloc[k - 19:k + 1].mean()
        e["dollar_vol_20d"] = np.log10(dv) if dv and dv > 0 else np.nan
        # size: raw (split-unadjusted) close x SEC shares outstanding filed before the entry day
        shares, ts_sh = shares_outstanding(cf, entry_day.date())
        raw = close.iloc[k] * float(np.prod(sp[sp.index > days[k]].values)) if len(sp) else close.iloc[k]
        mcap = raw * shares if shares and raw and not np.isnan(shares) else np.nan
        # sanity: multi-class reporters (e.g. BRK: Class A share count, Class B price) give absurd values;
        # a stock trading > 10% of its market cap per day on average, or < $200M cap, is a data error here
        if not np.isnan(mcap) and (mcap < 2e8 or (dv and dv / mcap > 0.10)):
            mcap = np.nan
        e["log_mktcap"] = np.log10(mcap) if not np.isnan(mcap) else np.nan
        e["ts_mcap"] = max(e["ts_px"], ts_sh) if not np.isnan(mcap) else np.nan
        e["rev_yoy"], e["eps_yoy"], e["ts_xbrl"] = xbrl_features(cf, entry_day.date())
        evs.append(e)
    # own history: previous reports known before this entry, and their 1-day reactions realised before it
    for e in evs:
        prev = [x for x in evs if x["ts_report"] < e["ts_entry"] and x is not e][-HIST_N:]
        surp = [x["post_surprise"] for x in prev if not np.isnan(x["post_surprise"])]
        beats = [x["beat"] for x in prev if not np.isnan(x["beat"])]
        e["n_prior_reports"] = float(len(prev))
        e["beat_rate_8q"] = np.mean(beats) if len(beats) >= MIN_HIST else np.nan
        e["avg_surprise_8q"] = np.mean(surp) if len(surp) >= MIN_HIST else np.nan
        e["ts_hist"] = max(x["ts_report"] for x in prev) if prev else np.nan
        if not prev:
            e["n_prior_reports"] = np.nan                 # nothing to time-stamp
        reacts = [x for x in evs if x is not e and not np.isnan(x.get(EXIT_TS[1], np.nan))
                  and x[EXIT_TS[1]] < e["ts_entry"]][-HIST_N:]
        rv = [x[LABELS[1]] for x in reacts]
        e["react_mean_8q"] = np.mean(rv) if len(rv) >= MIN_HIST else np.nan
        e["react_std_8q"] = np.std(rv, ddof=1) if len(rv) >= MIN_HIST else np.nan
        e["ts_react"] = max(x[EXIT_TS[1]] for x in reacts) if len(rv) >= MIN_HIST else np.nan
    return evs


def add_peer_features(df):
    """Median surprise / 1-day reaction of same-sector companies that reported in the 45 days before the
    entry (surprise known at their report, reaction known at their +1-day close) — both before the entry."""
    for col in ("peer_surprise_med", "peer_react_med", "n_peers", "ts_peer_surprise", "ts_peer_react"):
        df[col] = np.nan
    win = PEER_WINDOW_DAYS * 86400
    for _, g in df.groupby("sector"):
        idx = g.index.values
        known, surp, tick = g["ts_report"].values, g["post_surprise"].values, g["ticker"].values
        ex1, r1, entry = g[EXIT_TS[1]].values, g[LABELS[1]].values, g["ts_entry"].values
        for n, j in enumerate(idx):
            other = (tick != tick[n]) & (known >= entry[n] - win)
            m = other & (known < entry[n]) & ~np.isnan(surp)
            if m.any():
                df.at[j, "peer_surprise_med"] = np.median(surp[m])
                df.at[j, "n_peers"] = float(m.sum())
                df.at[j, "ts_peer_surprise"] = known[m].max()
            m2 = other & ~np.isnan(ex1) & (ex1 < entry[n]) & ~np.isnan(r1)
            if m2.any():
                df.at[j, "peer_react_med"] = np.median(r1[m2])
                df.at[j, "ts_peer_react"] = ex1[m2].max()
    return df


def fetch_one(sym, sector, start, refresh, ciks):
    px = prices(sym, start, refresh)
    rows = earnings_dates(sym, refresh)
    fh = finnhub_timing(sym, start, refresh)
    cf = None
    cik = (ciks.get(sym.replace("-", ".")) or (None,))[0]
    if cik and sec_fetcher():
        try:
            cf = sec_facts(cik, refresh)
        except Exception as e:
            skip(sym, f"SEC facts unavailable ({e}) - XBRL/size features empty")
    elif sec_fetcher():
        skip(sym, "no SEC CIK - XBRL/size features empty")
    return sym, sector, px, rows, fh, cf


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=float, default=4, help="events with an entry in the last N years")
    ap.add_argument("--limit", type=int, help="random sample of N tickers (seed 7)")
    ap.add_argument("--tickers", help="comma-separated tickers instead of the index members")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    uni = universe(a.refresh)
    if a.tickers:
        want = [t.strip().upper().replace(".", "-") for t in a.tickers.split(",") if t.strip()]
        uni = uni.set_index("ticker").reindex(want).reset_index()
        uni["sector"] = uni["sector"].fillna("Unknown")
    elif a.limit:
        uni = uni.sample(n=min(a.limit, len(uni)), random_state=7)
    cut = pd.Timestamp.now().normalize() - pd.Timedelta(days=int(a.years * 365.25))
    start = (cut - pd.Timedelta(days=int(2.5 * 365))).date().isoformat()   # + history for the features
    if not sec_fetcher():
        print("WARNING: SEC_USER_AGENT (name + email) not set: XBRL growth and market cap will be empty")
    ciks = sec_ciks() if sec_fetcher() else {}
    spy = prices("SPY", start, a.refresh)
    data = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_one, r.ticker, r.sector, start, a.refresh, ciks): r.ticker for r in uni.itertuples()}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                data.append(f.result())
            except Exception as e:
                skip(futs[f], f"ticker skipped: {e}")
            if n % 50 == 0 or n == len(futs):
                print(f"  fetched {n}/{len(futs)} tickers ({time.time() - t0:.0f}s)")
    evs = []
    for sym, sector, px, rows, fh, cf in data:
        try:
            evs += ticker_events(sym, sector, px, spy, rows, fh, cf)
        except Exception as e:
            skip(sym, f"event build failed: {e!r}")
    if not evs:
        raise SystemExit("no events collected")
    df = add_peer_features(pd.DataFrame(evs).reset_index(drop=True))
    before = len(df)
    df = df[pd.to_datetime(df["entry_date"]) >= cut].sort_values("ts_entry").reset_index(drop=True)
    problems, unverifiable = C.check_no_lookahead(df, strict=True)
    df.to_csv(C.EVENTS_CSV, index=False)
    sk = pd.DataFrame(skipped)
    sk.to_csv(C.SKIPPED_CSV, index=False)
    print(f"\n{len(df)} events from {df['ticker'].nunique()} tickers ({df['entry_date'].min()} .. "
          f"{df['entry_date'].max()}; {before - len(df)} older events used only as history) -> {C.EVENTS_CSV}")
    print(f"look-ahead check passed: every feature timestamp < entry timestamp. Not verifiable: {unverifiable}")
    print("feature coverage: " + ", ".join(f"{f} {df[f].notna().mean():.0%}" for f in C.NUMERIC))
    if len(sk):
        print(f"skipped {len(sk)} (see {C.SKIPPED_CSV}): "
              + "; ".join(f"{k} x{v}" for k, v in sk["reason"].str.replace(r"\(.*", "", regex=True)
                          .value_counts().head(8).items()))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
