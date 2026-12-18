"""Can free alternative data predict earnings BEFORE the report? (consumer-facing S&P 500/400 companies)

    python altdata.py               # Wikipedia pageviews
    python altdata.py --trends      # + Google Trends via pytrends (unofficial API, rate-limited, cached)

Universe: current S&P 500/400 members in consumer-facing GICS sub-industries (retail, restaurants, travel &
leisure, apparel & footwear, consumer electronics, interactive media / entertainment / games) + AAPL, UBER,
LYFT. Articles: the company's own article (linked from the Wikipedia index table) + main brand articles
for multi-brand companies (BRANDS, hand-written), each with all its redirects (older titles carry the views
from before a page move). Daily user pageviews from the Wikimedia REST API (en.wikipedia, all access).

Features (all from data before the entry = the close before the report; day D's views are complete at
00:00 UTC of D+1, i.e. before the next US close):
  pv_yoy / pv_qoq     mean log daily views, last 91 days before the entry day vs the same 91 days a year
                      earlier / the 91 days before
  pv_accel            pv_yoy minus the same measure one quarter earlier
  pv_fq_yoy / _qoq    the same on the estimated fiscal quarter being reported (end = last quarter end
                      FILED before the entry + 91 days, from SEC XBRL)
  pv_level            log mean daily views (attention size)
  tr_yoy / tr_qoq     Google Trends weekly interest, same windows (with --trends; ratios are scale-free,
                      but Trends values are sampled and re-normalised per request: not point-in-time)
Targets: (1) EPS beat vs consensus (yfinance), revenue growth acceleration (this quarter's YoY revenue
growth from SEC filings minus the previous quarter's: a consensus-free proxy, since free revenue estimates
aren't available; with FINNHUB_KEY the real revenue surprise is added), and (2) excess return vs SPY from
the close before the report to +1/+3 days.
Walk-forward by quarter with purging (a training label must be known before the test quarter starts),
logistic + gradient boosting, on ALT features, BASE features (earnings_model) and BASE+ALT. Return tests use
score thresholds fixed from the training set (tradable in real time) and framework.evaluate (0.3% costs,
quarters vs baseline, same-day vol-matched). Then a $200 portfolio simulation vs buy & hold SPY.
"""
import argparse
import io
import json
import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import framework as F
import common as EC                       # earnings_model/common.py
from vendor.day_trader import facts as dt_facts

CONSUMER_SUBIND = {
    "Apparel Retail", "Automotive Retail", "Broadline Retail", "Computer & Electronics Retail",
    "Consumer Staples Merchandise Retail", "Food Retail", "Drug Retail", "Home Improvement Retail",
    "Homefurnishing Retail", "Other Specialty Retail", "Restaurants", "Hotels, Resorts & Cruise Lines",
    "Casinos & Gaming", "Leisure Facilities", "Passenger Airlines", "Apparel, Accessories & Luxury Goods",
    "Footwear", "Leisure Products", "Consumer Electronics", "Interactive Media & Services",
    "Interactive Home Entertainment", "Movies & Entertainment"}
EXTRA = {"AAPL", "UBER", "LYFT"}
BRANDS = {   # main consumer brands of multi-brand companies (Wikipedia titles; resolved through redirects)
    "YUM": ["KFC", "Taco Bell", "Pizza Hut"], "DRI": ["Olive Garden", "LongHorn Steakhouse"],
    "GOOGL": ["Google Search", "YouTube"], "GOOG": ["Google Search", "YouTube"],
    "META": ["Facebook", "Instagram", "WhatsApp"], "BKNG": ["Booking.com", "Priceline.com", "Kayak.com"],
    "EXPE": ["Expedia", "Vrbo", "Hotels.com"], "TJX": ["TJ Maxx", "Marshalls", "HomeGoods"],
    "GAP": ["Old Navy", "Banana Republic", "Athleta", "Gap Inc."], "ANF": ["Hollister Co."],
    "TPR": ["Coach New York", "Kate Spade New York"], "PVH": ["Calvin Klein", "Tommy Hilfiger"],
    "DECK": ["Hoka One One", "UGG (brand)"], "CCL": ["Carnival Cruise Line", "Princess Cruises"],
    "RCL": ["Royal Caribbean International", "Celebrity Cruises"], "NCLH": ["Norwegian Cruise Line"],
    "DIS": ["Disney+", "Walt Disney World", "Disneyland"], "WBD": ["Max (streaming service)", "HBO"],
    "DLTR": ["Family Dollar"], "TTWO": ["Grand Theft Auto", "Rockstar Games"], "EA": ["EA Sports FC"],
    "MAR": ["Marriott Bonvoy"], "HLT": ["Hilton Hotels & Resorts"], "LVS": ["The Venetian Las Vegas"],
    "MGM": ["Bellagio (resort)", "BetMGM"], "WYNN": ["Wynn Las Vegas"], "DKNG": ["DraftKings"],
    "HAS": ["Monopoly (game)", "Nerf"], "MAT": ["Barbie", "Hot Wheels"], "NFLX": [], "LULU": [],
    "AMZN": ["Amazon Prime"], "AAPL": ["iPhone"], "EBAY": [], "ETSY": [], "CMG": [], "SBUX": [],
    "MCD": [], "DPZ": [], "WING": ["Wingstop"], "TXRH": ["Texas Roadhouse"], "CAVA": ["Cava (restaurant)"],
    "ULTA": [], "BBY": [], "HD": [], "LOW": [], "COST": [], "WMT": [], "TGT": [], "KR": [],
}
WM_UA = {"User-Agent": "earnings-research-script/1.0 (research; python-requests)"}
PV_START = "20150701"
WIN = 91


# ------------------------------------------------------------------ universe + articles
def consumer_universe():
    rows = []
    for idx in ("sp500", "sp400"):
        html = F.web_get(F.WIKI[idx], F.DATA / "wiki" / f"{idx}.html")
        for t in pd.read_html(io.StringIO(html), extract_links="body"):
            cols = [str(c) for c in t.columns]
            if "GICS Sub-Industry" not in cols or len(t) < 100:
                continue
            for r in t.itertuples(index=False):
                d = dict(zip(cols, r))
                sym = d["Symbol"][0].strip().upper().replace(".", "-")
                sub = re.sub(r"\[\d+\]", "", d["GICS Sub-Industry"][0]).strip()
                href = d["Security"][1] or ""
                title = urllib.parse.unquote(href.rsplit("/wiki/", 1)[-1]).replace("_", " ") if "/wiki/" in href else None
                if sub in CONSUMER_SUBIND or sym in EXTRA:
                    rows.append({"ticker": sym, "index": idx, "sub_industry": sub, "company": d["Security"][0],
                                 "article": title})
            break
    return pd.DataFrame(rows).drop_duplicates("ticker")


OFFLINE = False   # --offline: use only cached titles/pageviews, never hit the network


def resolve(title):
    """(canonical title, [redirect titles]) via the MediaWiki API, cached; None if the page doesn't exist."""
    path = F.DATA / "altdata" / "titles" / (re.sub(r"[^\w.-]", "_", title)[:120] + ".json")
    if path.exists():
        j = json.loads(path.read_text(encoding="utf-8"))
        return (j["title"], j["redirects"]) if j else None
    if OFFLINE:
        return None
    params ={"action": "query", "titles": title, "redirects": 1, "prop": "redirects", "rdlimit": "max",
              "rdnamespace": 0, "format": "json"}
    r = None
    for k in range(6):                                   # rate limits come back as HTML / 429: back off
        try:
            resp = requests.get("https://en.wikipedia.org/w/api.php", params=params, headers=WM_UA, timeout=30)
            if resp.status_code == 200:
                r = resp.json()
                break
        except (requests.RequestException, ValueError):
            pass
        time.sleep(10 * (k + 1))
    if r is None:
        raise RuntimeError(f"Wikipedia API unavailable for {title!r}")
    pages = list(r.get("query", {}).get("pages", {}).values())
    out = None
    if pages and "missing" not in pages[0]:
        out = {"title": pages[0]["title"], "redirects": [x["title"] for x in pages[0].get("redirects", [])]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return (out["title"], out["redirects"]) if out else None


def pageviews(title):
    """Daily user pageviews of one exact title (pd.Series, UTC dates), cached."""
    path = F.DATA / "altdata" / "pv" / (re.sub(r"[^\w.-]", "_", title)[:120] + ".csv")
    if path.exists():
        if path.stat().st_size <= 5:
            return pd.Series(dtype=float)
        s = pd.read_csv(path, index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, errors="coerce")   # tolerate a file truncated by a killed run
        s = pd.to_numeric(s, errors="coerce")
        return s[s.index.notna() & s.notna()]
    if OFFLINE:
        return pd.Series(dtype=float)
    end =(pd.Timestamp.utcnow() - pd.Timedelta(days=1)).strftime("%Y%m%d")
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
           f"{urllib.parse.quote(title.replace(' ', '_'), safe='')}/daily/{PV_START}/{end}")
    r = None
    for k in range(6):
        try:
            r = requests.get(url, headers=WM_UA, timeout=30)
            if r.status_code in (200, 404):
                break
        except requests.RequestException:
            r = None
        time.sleep(5 * (k + 1))
    if r is None or r.status_code not in (200, 404):
        return pd.Series(dtype=float)                    # transient failure: don't cache, retry next run
    s = pd.Series(dtype=float)
    if r.status_code == 200:
        items = r.json().get("items", [])
        s = pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in items}, dtype=float)
    path.parent.mkdir(parents=True, exist_ok=True)
    s.rename("views").to_csv(path) if len(s) else path.write_text("")
    return s


def attention_series(titles, max_redirects=10):
    """Sum of daily views over the articles and their redirects; also returns the resolved titles."""
    resolved, all_titles = [], []
    for t in titles:
        x = resolve(t)
        if x:
            resolved.append(x[0])
            all_titles += [x[0]] + x[1][:max_redirects]
    all_titles = list(dict.fromkeys(all_titles))
    with ThreadPoolExecutor(8) as ex:
        series = list(ex.map(pageviews, all_titles))
    series = [s[~s.index.duplicated()] for s in series if len(s)]
    if not series:
        return None, resolved
    tot = pd.concat(series, axis=1).fillna(0).sum(axis=1).sort_index()
    idx = pd.date_range(PV_START, tot.index.max(), freq="D")
    return tot.reindex(idx).fillna(0), resolved


def trends_series(keyword):
    """Weekly Google Trends interest (5 years, US) via pytrends, cached; None if blocked/unavailable."""
    path = F.DATA / "altdata" / "trends" / (re.sub(r"[^\w.-]", "_", keyword)[:100] + ".csv")
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0] if path.stat().st_size > 5 else None
    try:
        from pytrends.request import TrendReq
        tr = TrendReq(hl="en-US", tz=300, timeout=(10, 30))
        tr.build_payload([keyword], timeframe="today 5-y", geo="US")
        df = tr.interest_over_time()
        time.sleep(6)                                        # be gentle: Google throttles hard
    except Exception as e:                                   # noqa: BLE001 - 429 etc.
        print(f"  trends '{keyword}': {type(e).__name__} {str(e)[:80]}")
        return "blocked"
    path.parent.mkdir(parents=True, exist_ok=True)
    if df is None or df.empty:
        path.write_text("")
        return None
    s = df[keyword].astype(float)
    s.to_csv(path)
    return s


# ------------------------------------------------------------------ features
def window_feats(s, end_day, prefix, start=None):
    """log-mean growth of the window [end_day-WIN+1, end_day] (or [start, end_day]) vs a year earlier / the
    previous window. s: daily (or weekly) series indexed by date."""
    if s is None or end_day is None:
        return {}
    start = start if start is not None else end_day - pd.Timedelta(days=WIN - 1)
    n = (end_day - start).days + 1

    def m(a, b):
        x = s[(s.index >= a) & (s.index <= b)]
        return np.log1p(x).mean() if len(x) >= max(3, n // 14) else np.nan
    cur = m(start, end_day)
    ya = m(start - pd.Timedelta(days=364), end_day - pd.Timedelta(days=364))
    pq = m(start - pd.Timedelta(days=n), start - pd.Timedelta(days=1))
    pya = m(start - pd.Timedelta(days=n + 364), start - pd.Timedelta(days=365))
    out = {f"{prefix}_yoy": cur - ya, f"{prefix}_qoq": cur - pq}
    if prefix in ("pv", "tr"):
        out[f"{prefix}_accel"] = (cur - ya) - (pq - pya)
    return out


def quarterly_revenue(cf):
    """[(end, value, filed)] quarterly revenue from reduced SEC company facts (Q4 = FY - Q1..Q3)."""
    g = (cf or {}).get("facts", {}).get("us-gaap", {})
    q, fy = {}, []
    for c in dt_facts.CONCEPTS["revenue"]:
        for f in g.get(c, {}).get("units", {}).get("USD", []):
            if not (f.get("start") and f.get("end") and f.get("filed")):
                continue
            s, e = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
            dur = (e - s).days
            if 80 <= dur <= 100:
                if e not in q or f["filed"] < q[e][1]:
                    q[e] = (float(f["val"]), f["filed"], s)          # as first reported
            elif 350 <= dur <= 380:
                fy.append((s, e, float(f["val"]), f["filed"]))
    for s, e, v, filed in fy:
        if e in q:
            continue
        inside = [k for k in q if q[k][2] >= s - pd.Timedelta(days=7) and k < e - pd.Timedelta(days=30)]
        if len(inside) == 3:
            q[e] = (v - sum(q[k][0] for k in inside), filed, e - pd.Timedelta(days=90))
    return sorted((e, v, filed) for e, (v, filed, _) in q.items())


def revenue_target(qr, report_day):
    """(accel, label_filed_ts) for the quarter reported on report_day; also the last quarter end filed before."""
    def near(e, target, tol=12):
        c = [x for x in qr if abs((x[0] - target).days) <= tol]
        return c[0] if c else None
    rep = [x for x in qr if report_day - pd.Timedelta(days=110) < x[0] <= report_day]
    if not rep:
        return np.nan, np.nan
    e, v, filed = rep[-1]
    ya, pq = near(e, e - pd.Timedelta(days=364)), near(e, e - pd.Timedelta(days=91))
    pya = near(e, e - pd.Timedelta(days=455)) if pq else None
    if not (ya and pq and pya) or ya[1] <= 0 or pya[1] <= 0:
        return np.nan, np.nan
    accel = (v / ya[1] - 1) - (pq[1] / pya[1] - 1)
    return accel, F.et_ts(pd.Timestamp(filed), 23, 59)


def last_filed_quarter_end(qr, before_day):
    ok = [e for e, v, filed in qr if pd.Timestamp(filed) < before_day]
    return max(ok) if ok else None


# ------------------------------------------------------------------ walk-forward
def make_models(num, cat):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    lr = [("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                            ("sc", StandardScaler())]), num)]
    gb = [("num", "passthrough", num)]
    if cat:
        lr.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
        gb.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return {"logistic": Pipeline([("pre", ColumnTransformer(lr)), ("m", LogisticRegression(C=0.1, max_iter=3000))]),
            "gboost": Pipeline([("pre", ColumnTransformer(gb)), ("m", HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=30, l2_regularization=1.0,
                random_state=0))])}


def walk_forward(d, ycol, label_ts, num, cat, min_q=4, min_n=200, min_test=15):
    """Out-of-sample scores per test quarter + the training-set top-10%/20% score thresholds."""
    d = d[d[ycol].notna()]
    out = []
    for q in sorted(d["quarter"].unique()):
        q0 = pd.Timestamp(q.start_time, tz=F.TZ).timestamp()
        tr, te = d[d[label_ts] < q0], d[d["quarter"] == q]
        if tr["quarter"].nunique() < min_q or len(tr) < min_n or len(te) < min_test or tr[ycol].nunique() < 2:
            continue
        for name, m in make_models(num, cat).items():
            m.fit(tr[num + cat], tr[ycol].astype(int))
            s_tr = m.predict_proba(tr[num + cat])[:, 1]
            s = m.predict_proba(te[num + cat])[:, 1]
            out.append(pd.DataFrame({"event_id": te["event_id"].values, "quarter": str(q), "model": name,
                                     "score": s, "y": te[ycol].astype(int).values,
                                     "thr10": np.quantile(s_tr, 0.9), "thr20": np.quantile(s_tr, 0.8)}))
    return pd.concat(out) if out else pd.DataFrame()


def auc_report(p):
    from sklearn.metrics import roc_auc_score
    res = {}
    for m, g in p.groupby("model"):
        per_q = [roc_auc_score(x["y"], x["score"]) for _, x in g.groupby("quarter") if x["y"].nunique() == 2]
        res[m] = (roc_auc_score(g["y"], g["score"]) if g["y"].nunique() == 2 else np.nan,
                  sum(a > 0.5 for a in per_q), len(per_q), len(g))
    return res


# ------------------------------------------------------------------ $200 simulation
def simulate(trades, m, start_day, end_day, capital=200.0, slots=5):
    """trades: DataFrame(ticker, entry_day, exit_day) chronologically. Each trade gets equity/slots (capped
    by free cash), fractional shares, 0.15% cost per side; idle cash earns 0. Returns (final, n, exposure,
    max drawdown) and SPY buy & hold over [start_day, end_day]."""
    cash, open_pos, n, curve = capital, [], 0, []
    days = m.days[(m.days >= start_day) & (m.days <= end_day)]
    by_entry = {d: g for d, g in trades.groupby("entry_day")}
    invested_days = 0
    for d in days:
        ds = d.date().isoformat()
        still = []
        for p in open_pos:                                  # exits at this close
            v = p["px"](m.day_index(d))
            if np.isfinite(v):
                p["last"] = v
            if p["exit_day"] <= ds:
                cash += p["units"] * p["last"] * (1 - F.COST / 2)
            else:
                still.append(p)
        open_pos = still
        value = cash + sum(p["units"] * p["last"] for p in open_pos)
        for t in (by_entry.get(ds, pd.DataFrame()).itertuples() if ds in by_entry else []):
            s = m.series(t.ticker)
            i = m.day_index(d)
            if s is None or not np.isfinite(s["c"][i]):
                continue
            amt = min(cash, value / slots)
            if amt < 1:
                continue
            cash -= amt
            px = (lambda s: lambda j: s["c"][j] if np.isfinite(s["c"][j]) else np.nan)(s)
            open_pos.append({"units": amt * (1 - F.COST / 2) / s["c"][i], "px": px, "exit_day": t.exit_day,
                             "last": s["c"][i]})
            n += 1
        invested_days += bool(open_pos)
        curve.append(cash + sum(p["units"] * p["last"] for p in open_pos))
    curve = pd.Series(curve, index=days)
    dd = float((curve / curve.cummax() - 1).min()) if len(curve) else np.nan
    i0, i1 = m.day_index(days[0]), m.day_index(days[-1])
    spy = capital * m.sc[i1] / m.sc[i0]
    return {"final": float(curve.iloc[-1]), "trades": n, "exposure": invested_days / max(1, len(days)),
            "max_dd": dd, "spy_final": float(spy)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trends", action="store_true", help="also fetch Google Trends via pytrends (slow, unofficial)")
    ap.add_argument("--offline", action="store_true", help="use only cached Wikipedia data (skip uncached titles)")
    a = ap.parse_args()
    global OFFLINE
    OFFLINE = a.offline
    uni = consumer_universe()
    ev_all = pd.read_csv(EC.EVENTS_CSV)
    ev = ev_all[ev_all["ticker"].isin(uni["ticker"])].reset_index(drop=True)
    print(f"consumer universe: {len(uni)} S&P 500/400 companies ({uni['index'].value_counts().to_dict()}); "
          f"{ev['ticker'].nunique()} with earnings events, {len(ev)} events {ev['entry_date'].min()} .. "
          f"{ev['entry_date'].max()}")

    # articles -> attention series
    att, mapped = {}, []
    for r in uni.itertuples():
        titles = ([r.article] if r.article else []) + BRANDS.get(r.ticker, [])
        s, resolved = attention_series(titles) if titles else (None, [])
        if s is not None and s.sum() > 0:
            att[r.ticker] = s
        mapped.append({"ticker": r.ticker, "company": r.company, "articles": "; ".join(resolved),
                       "n_articles": len(resolved), "mean_daily_views_2025": float(s.loc["2025"].mean())
                       if s is not None and len(s.loc["2025"]) else np.nan})
    mp = pd.DataFrame(mapped)
    mp.to_csv(F.DATA / "altdata_articles.csv", index=False)
    print(f"Wikipedia: {len(att)}/{len(uni)} companies mapped to >= 1 article with pageviews "
          f"({int((mp['n_articles'] > 1).sum())} with brand articles too); missing: "
          f"{sorted(set(uni['ticker']) - set(att))[:20]}")

    trends, blocked = {}, False
    if a.trends:
        for r in uni.itertuples():
            if blocked:
                break
            kw = re.sub(r"\b(Inc\.?|Corporation|Corp\.?|Holdings?|Company|Co\.|plc|Ltd\.?|Group|Brands)\b", "",
                         r.company).replace(",", "").strip()
            s = trends_series(kw)
            if isinstance(s, str):
                blocked = True
                print("  Google Trends blocked this client (HTTP 429/400): continuing with what's cached")
            elif s is not None:
                trends[r.ticker] = s
        print(f"Google Trends (unofficial): {len(trends)}/{len(uni)} companies")

    # features + targets
    ciks = {}
    try:
        p = EC.HERE / "data" / "sec" / "company_tickers.json"
        ciks = {k.replace(".", "-"): v[0] for k, v in json.loads(p.read_text()).items()}
    except FileNotFoundError:
        pass
    revq = {}
    for t in ev["ticker"].unique():
        cik = ciks.get(t)
        p = EC.HERE / "data" / "sec" / f"CIK{cik}.json"
        revq[t] = quarterly_revenue(json.loads(p.read_text())) if cik and p.exists() else []
    rows = []
    for e in ev.itertuples():
        entry = pd.Timestamp(e.entry_date)
        last = entry - pd.Timedelta(days=1)                    # views complete before the entry close
        f = {"event_id": e.Index, "ts_alt": pd.Timestamp(entry.date(), tz="UTC").timestamp()}  # 00:00 UTC, entry day
        s = att.get(e.ticker)
        if s is not None:
            f.update(window_feats(s, last, "pv"))
            x = s[(s.index > last - pd.Timedelta(days=WIN)) & (s.index <= last)]
            f["pv_level"] = np.log1p(x.mean()) if len(x) else np.nan
            qe = last_filed_quarter_end(revq.get(e.ticker, []), entry)
            if qe is not None:
                fq_end = min(qe + pd.Timedelta(days=91), last)
                fq = window_feats(s, fq_end, "pvfq", start=qe + pd.Timedelta(days=1))
                f.update({"pv_fq_yoy": fq.get("pvfq_yoy"), "pv_fq_qoq": fq.get("pvfq_qoq")})
        if e.ticker in trends:
            f.update(window_feats(trends[e.ticker], last - pd.Timedelta(days=6), "tr"))  # last complete week
        accel, rts = revenue_target(revq.get(e.ticker, []), pd.Timestamp(e.report_date))
        f.update({"rev_accel": accel, "ts_rev_label": rts})
        rows.append(f)
    X = pd.DataFrame(rows).set_index("event_id")
    d = ev.join(X)
    d["event_id"] = d.index
    d["quarter"] = pd.PeriodIndex(pd.to_datetime(d["entry_date"]), freq="Q")
    d["sector"] = d["sector"].fillna("Unknown")
    d["y_beat"] = d["beat"]
    d["y_rev_up"] = np.where(d["rev_accel"].notna(), (d["rev_accel"] > 0).astype(float), np.nan)
    d["ts_beat_label"] = d["ts_report"]
    alt = [c for c in ["pv_yoy", "pv_qoq", "pv_accel", "pv_fq_yoy", "pv_fq_qoq", "pv_level",
                       "tr_yoy", "tr_qoq", "tr_accel"] if c in d and d[c].notna().mean() > 0.3]
    # no look-ahead: alt features from data complete before the entry close; labels after it
    late = d[alt].notna().any(axis=1) & ~(d["ts_alt"] < d["ts_entry"])
    assert not late.any(), f"{int(late.sum())} events with alternative data not before the entry"
    EC.check_no_lookahead(d, strict=True)
    print(f"events with pageview features: {int(d['pv_yoy'].notna().sum())}/{len(d)}; with revenue-acceleration "
          f"label: {int(d['rev_accel'].notna().sum())}; ALT features used: {alt}")
    print("look-ahead check passed (pageviews end the UTC day before the entry day; base features as in "
          "earnings_model)")
    d.to_csv(F.DATA / "altdata_events.csv", index=False)

    sets = {"ALT": (alt, []), "BASE": (EC.NUMERIC, ["sector"]), "BASE+ALT": (EC.NUMERIC + alt, ["sector"])}
    targets = {"EPS beat": ("y_beat", "ts_beat_label"), "revenue growth accelerates": ("y_rev_up", "ts_rev_label"),
               "+1d excess > 0": ("y_r1", "ts_exit_1d"), "+3d excess > 0": ("y_r3", "ts_exit_3d")}
    d["y_r1"] = np.where(d["ex_ret_1d"].notna(), (d["ex_ret_1d"] > 0).astype(float), np.nan)
    d["y_r3"] = np.where(d["ex_ret_3d"].notna(), (d["ex_ret_3d"] > 0).astype(float), np.nan)
    print("\n=== out-of-sample AUC (purged walk-forward by quarter); 'q>0.5' = test quarters with AUC > 0.5")
    print(f"{'target':<28}{'features':<10}{'model':<10}{'AUC':>7}{'q>0.5':>8}{'n':>7}")
    preds = {}
    for tname, (ycol, lts) in targets.items():
        for sname, (num, cat) in sets.items():
            p = walk_forward(d, ycol, lts, num, cat)
            if p.empty:
                print(f"{tname:<28}{sname:<10}  not enough history"); continue
            preds[(tname, sname)] = p
            for mname, (auc, k, nq, n) in auc_report(p).items():
                print(f"{tname:<28}{sname:<10}{mname:<10}{auc:>7.3f}{f'{k}/{nq}':>8}{n:>7}")

    # return tests through the framework: close before the report -> +1/+3 days
    uni_all = F.universe()
    m = F.Market(uni_all["ticker"].tolist())
    pre = d.copy()
    pre["public_ts"] = [F.et_ts(x, 9, 29, 59) for x in pre["entry_date"]]       # entry day = entry_date
    mp_, drops = m.measure(pre[["event_id", "ticker", "public_ts", "entry_date"]])
    assert (mp_["entry_day"] == mp_["entry_date"]).all()
    mp_ = mp_.merge(d[["event_id"] + alt], on="event_id", how="left")
    # rules with thresholds from PRIOR events only (expanding quantiles, known at entry)
    mp_ = mp_.sort_values("ts_close")
    for c in ("pv_yoy", "pv_accel"):
        if c in mp_:
            hist = mp_[c].shift(1)
            mp_[f"{c}_q80"] = hist.expanding(min_periods=200).quantile(0.8)
            mp_[f"{c}_q20"] = hist.expanding(min_periods=200).quantile(0.2)
    groups, sel_for_sim = {}, {}
    for h, tname in ((1, "+1d excess > 0"), (3, "+3d excess > 0")):
        for sname in ("ALT", "BASE+ALT"):
            p = preds.get((tname, sname))
            if p is None:
                continue
            for mname, g in p.groupby("model"):
                for b, col in ((10, "thr10"), (20, "thr20")):
                    ids = set(g.loc[g["score"] >= g[col], "event_id"])
                    name = f"[+{h}d] {sname} {mname} top {b}% (train threshold)"
                    groups[name] = (lambda ids: lambda x, e: x["event_id"].isin(ids))(ids)
                    sel_for_sim[name] = (ids, h)
    for c in ("pv_yoy", "pv_accel"):
        if f"{c}_q80" in mp_:
            groups[f"{c} in top 20% of prior events"] = (lambda c: lambda x, e: x[c] > x[f"{c}_q80"])(c)
            groups[f"{c} in bottom 20% of prior events"] = (lambda c: lambda x, e: x[c] < x[f"{c}_q20"])(c)
            for h in (1, 3):
                sel_for_sim[f"[+{h}d] {c} top 20% of prior events"] = (
                    set(mp_.loc[mp_[c] > mp_[f"{c}_q80"], "event_id"]), h)
    tested = set().union(*[set(p["event_id"]) for p in preds.values()]) if preds else set()
    mt = mp_[mp_["event_id"].isin(tested)]
    res = pd.concat([F.evaluate("alt data (consumer)", mt,
                                {k: v for k, v in groups.items() if not k.startswith("[+") or k.startswith(f"[+{h}d]")},
                                horizons=(h,), entries=("close",), label="close before report")
                     for h in (1, 3)], ignore_index=True)
    F.print_results(res, "Alternative data -> earnings reaction (consumer S&P 500/400; entry = close before the report)")
    F.save_results(res, "altdata")

    # $200 portfolio simulation over the test period
    if len(mt):
        start, end = pd.Timestamp(mt["entry_day"].min()), m.days[-1]
        def trades(ids, h):
            t = mt[mt["event_id"].isin(ids)][["ticker", "entry_day"]].copy()
            t["exit_day"] = [m.days[min(m.day_index(x) + h, m.n - 1)].date().isoformat() for x in t["entry_day"]]
            return t.sort_values("entry_day")
        print(f"\n=== $200 portfolio simulation {start.date()} .. {end.date()} (each trade = equity/5, fractional "
              f"shares, 0.15% per side, idle cash earns 0) vs $200 buy & hold SPY")
        print(f"{'strategy':<58}{'final $':>9}{'trades':>8}{'exposure':>10}{'max DD':>8}{'SPY $':>8}")
        sims = {"[+1d] buy every event (baseline)": (set(mt["event_id"]), 1),
                "[+3d] buy every event (baseline)": (set(mt["event_id"]), 3), **sel_for_sim}
        out = []
        for name, (ids, h) in sims.items():
            r = simulate(trades(ids & set(mt["event_id"]), h), m, start, end)
            out.append({"strategy": name, **r})
            print(f"{name[:57]:<58}{r['final']:>9.2f}{r['trades']:>8}{r['exposure']:>9.0%}{r['max_dd']:>8.0%}"
                  f"{r['spy_final']:>8.2f}")
        pd.DataFrame(out).to_csv(F.DATA / "altdata_portfolio.csv", index=False)


if __name__ == "__main__":
    main()
