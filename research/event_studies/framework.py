"""Shared event-study framework (research only; nothing here is imported by bot.py).

Reuses the earnings_model conventions: local caches, the SEC rate limit (<= 8 requests/s with the user's
SEC_USER_AGENT) and the data.sec.gov DNS workaround (both from earnings_model/collect.py), quarters, a 0.3%
round-trip cost, volatility-matched comparisons and no-look-ahead assertions.

Event -> entries. Every event has `public_ts` (UTC epoch when it was public; date-only sources use the END of
that day, i.e. the next open). Entry (a) = the first regular OPEN (09:30 ET) strictly after public_ts; entry
(b) = the CLOSE of that same day. Exit = the close +h trading days after the entry day (both entries exit
at the same close, so they differ only by the entry price). Return = stock total return (Adj Close; the open
is dividend-adjusted with the same day's factor) minus SPY over the same span.

Tradability filter at the close before the entry day: raw (split-unadjusted) close >= $3 and 20-day average
dollar volume >= $1M.

Volatility match: on the entry day, each S&P 1500 stock that passes the same filter is put in a volatility
decile (std of daily returns over the 20 days ending at the previous close). The event's vol-matched return is
its excess return minus the mean excess return of the universe stocks in its decile, entered and exited on
the SAME days (same entry type). This controls for volatility and for the market on those days.
"""
import gzip
import io
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EM = ROOT / "research" / "earnings_model"
DATA = Path(os.getenv("EVENT_DATA_DIR", HERE / "data"))
TZ = "America/New_York"
COST = 0.003                                 # round trip
HORIZONS = (1, 3, 5, 10, 20)
ENTRIES = ("open", "close")
MIN_PRICE, MIN_DVOL = 3.0, 1e6
MIN_Q_EVENTS = 5                             # a quarter counts for a group only with >= 5 of its events
CONSISTENT = 0.70                            # >= 70% of counted quarters
MIN_QUARTERS = 6                             # and at least 6 counted quarters, or it can't pass
PRICE_START = "2019-01-01"
WEB_UA = "Mozilla/5.0 (compatible; earnings-research-script)"
ALL = "ALL (baseline)"
WIKI = {"sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
        "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"}

for p in (str(ROOT), str(EM)):
    if p not in sys.path:
        sys.path.insert(0, p)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
warnings.filterwarnings("ignore", category=RuntimeWarning)

# same DNS workaround as earnings_model/collect.py (data.sec.gov is a CNAME of www.sec.gov.edgekey.net)
_gai = socket.getaddrinfo


def _gai_with_sec_fallback(host, *a, **k):
    try:
        return _gai(host, *a, **k)
    except socket.gaierror:
        if host == "data.sec.gov":
            return _gai("www.sec.gov.edgekey.net", *a, **k)
        raise


if getattr(socket.getaddrinfo, "__name__", "") != "_gai_with_sec_fallback":
    socket.getaddrinfo = _gai_with_sec_fallback


def et_ts(day, hh=16, mm=0, ss=0):
    return pd.Timestamp(f"{pd.Timestamp(day).date()} {hh:02d}:{mm:02d}:{ss:02d}", tz=TZ).timestamp()


# ------------------------------------------------------------------ fetching (cached)
_sec_lock, _sec_last = threading.Lock(), [0.0]


def sec_user_agent():
    from vendor.day_trader import facts as dt_facts
    ua = dt_facts.user_agent(os.getenv("SEC_USER_AGENT"), None)
    if not ua:
        raise SystemExit("SEC_USER_AGENT (name + email) is required for SEC data: set it in .env")
    return ua


def sec_get(url, cache=None):
    """Bytes from sec.gov / data.sec.gov, <= 8 requests/s across threads, retried on 429/5xx, cached."""
    if cache is not None and Path(cache).exists():
        return Path(cache).read_bytes()
    ua = sec_user_agent()
    for k in range(5):
        with _sec_lock:
            gap = time.time() - _sec_last[0]
            if gap < 0.125:
                time.sleep(0.125 - gap)
            _sec_last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == 4:
                raise
            time.sleep(3 * (k + 1) ** 2)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == 4:
                raise
            time.sleep(3 * (k + 1) ** 2)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_bytes(data)
    return data


def web_get(url, cache=None, params=None):
    """Text from a public site (Wikipedia, openFDA) with a generic UA, cached."""
    if cache is not None and Path(cache).exists():
        return Path(cache).read_text(encoding="utf-8")
    for k in range(4):
        try:
            r = requests.get(url, params=params, headers={"User-Agent": WEB_UA}, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            break
        except requests.RequestException:
            if k == 3:
                raise
            time.sleep(3 * (k + 1) ** 2)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(r.text, encoding="utf-8")
    return r.text


def sec_tickers():
    """{TICKER: (cik10, title, exchange)} from SEC company_tickers_exchange.json (current listings only)."""
    j = json.loads(sec_get("https://www.sec.gov/files/company_tickers_exchange.json",
                           DATA / "sec" / "company_tickers_exchange.json"))
    f = j["fields"]
    out = {}
    for row in j["data"]:
        r = dict(zip(f, row))
        out[str(r["ticker"]).upper().replace(".", "-")] = (f"{int(r['cik']):010d}", r["name"], r["exchange"])
    return out


def universe(refresh=False):
    """Current S&P 500/400/600 members (ticker, sector, index) from Wikipedia."""
    path = DATA / "universe.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    rows = []
    for idx, url in WIKI.items():
        html = web_get(url, DATA / "wiki" / f"{idx}.html")
        for t in pd.read_html(io.StringIO(html)):
            sym = next((c for c in t.columns if str(c).lower() in ("symbol", "ticker symbol", "ticker")), None)
            sec = next((c for c in t.columns if "sector" in str(c).lower()), None)
            if sym is not None and sec is not None and len(t) > 100:
                for _, r in t.iterrows():
                    rows.append({"ticker": str(r[sym]).strip().upper().replace(".", "-"),
                                 "sector": str(r[sec]).strip(), "index": idx})
                break
    df = pd.DataFrame(rows).drop_duplicates("ticker")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"universe: {len(df)} tickers {df['index'].value_counts().to_dict()}")
    return df


def prices(sym, refresh=False):
    """Daily Open/Close/Adj Close/Volume/Stock Splits from yfinance since PRICE_START, cached (an empty
    file marks 'no data' so delisted tickers aren't retried). None if unavailable."""
    path = DATA / "prices" / f"{sym}.csv"
    if path.exists() and not refresh:
        if path.stat().st_size < 10:
            return None
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    h, err = None, None
    for k in range(3):
        try:
            h = yf.Ticker(sym).history(start=PRICE_START, auto_adjust=False, actions=True, raise_errors=False)
            err = None
            break
        except Exception as e:                    # noqa: BLE001 - throttling etc.: back off, don't cache
            err = e
            time.sleep(10 * (k + 1) ** 2)
    if err is not None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if h is None or h.empty or "Open" not in h:
        path.write_text("")
        return None
    h.index = h.index.tz_localize(None).normalize()
    h = h[["Open", "Close", "Adj Close", "Volume", "Stock Splits"]]
    h.to_csv(path)
    return h


def fetch_prices(symbols, workers=6, label="prices"):
    todo = [s for s in dict.fromkeys(symbols) if not (DATA / "prices" / f"{s}.csv").exists()]
    if not todo:
        return
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(prices, s) for s in todo]
        for n, _ in enumerate(as_completed(futs), 1):
            if n % 200 == 0 or n == len(todo):
                print(f"  {label}: {n}/{len(todo)} downloaded ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ market panel + vol-matched benchmark
class Market:
    def __init__(self, universe_tickers):
        spy = prices("SPY")
        self.days = spy.index
        self.n = len(self.days)
        f = spy["Adj Close"] / spy["Close"]
        self.so, self.sc = (spy["Open"] * f).values, spy["Adj Close"].values
        self.open_ts = np.array([et_ts(d, 9, 30) for d in self.days])
        self.close_ts = np.array([et_ts(d, 16) for d in self.days])
        self._series = {}
        fetch_prices(universe_tickers, label="universe prices")
        ok = [t for t in universe_tickers if self.series(t) is not None]
        self.tickers = ok
        S = [self.series(t) for t in ok]
        self.O = np.column_stack([s["o"] for s in S])
        self.C = np.column_stack([s["c"] for s in S])
        prev = lambda a: np.vstack([np.full((1, a.shape[1]), np.nan), a[:-1]])   # value at d-1
        raw_p, dv_p, self.vol_p = (prev(np.column_stack([s[k] for s in S])) for k in ("raw", "dv", "vol"))
        self.elig = (raw_p >= MIN_PRICE) & (dv_p >= MIN_DVOL) & np.isfinite(self.vol_p) & np.isfinite(self.C)
        v = np.where(self.elig, self.vol_p, np.nan)
        self.cuts = np.nanquantile(v, np.linspace(0.1, 0.9, 9), axis=1).T           # (days, 9)
        self.dec = np.where(self.elig, (self.vol_p[:, :, None] > self.cuts[:, None, :]).sum(-1), -1)
        self.bench = {}
        for e in ENTRIES:
            P, sP = (self.O, self.so) if e == "open" else (self.C, self.sc)
            for h in HORIZONS:
                Cx = np.full_like(self.C, np.nan)
                Cx[:-h] = self.C[h:]
                scx = np.full(self.n, np.nan)
                scx[:-h] = self.sc[h:]
                fwd = Cx / P - 1 - (scx / sP - 1)[:, None]
                b = np.full((self.n, 10), np.nan)
                for k in range(10):
                    b[:, k] = np.nanmean(np.where(self.dec == k, fwd, np.nan), axis=1)
                self.bench[(e, h)] = b
        print(f"market panel: {len(ok)} universe stocks, {self.days[0].date()} .. {self.days[-1].date()}; "
              f"median eligible per day {int(np.median(self.elig.sum(1)))}")

    def series(self, t):
        if t not in self._series:
            px = prices(t)
            if px is None or px.empty:
                self._series[t] = None
                return None
            px = px[~px.index.duplicated()].reindex(self.days)
            adj = px["Adj Close"]
            f = adj / px["Close"]
            sp = px["Stock Splits"].fillna(0).replace(0, 1)
            later = sp[::-1].cumprod()[::-1].shift(-1).fillna(1)            # product of splits after each day
            ret = adj.pct_change(fill_method=None)
            self._series[t] = {"o": (px["Open"] * f).values, "c": adj.values,
                               "raw": (px["Close"] * later).values,
                               "dv": (px["Close"] * px["Volume"]).rolling(20, min_periods=15).mean().values,
                               "vol": ret.rolling(20, min_periods=15).std().values}
        return self._series[t]

    def day_index(self, day):
        day = pd.Timestamp(day).normalize()
        i = self.days.searchsorted(day)
        return i if i < self.n and self.days[i] == day else None

    def measure(self, ev, exit_col=None):
        """ev: DataFrame with ticker, public_ts (+ anything else). Returns (measured events, drop counts).
        exit_col: optional column of dates; adds horizon 'x' = exit at the close of that trading day."""
        out, drops = [], {}
        drop = lambda why: drops.__setitem__(why, drops.get(why, 0) + 1)
        for r in ev.to_dict("records"):
            s = self.series(r["ticker"])
            if s is None:
                drop("no price history"); continue
            d = int(np.searchsorted(self.open_ts, r["public_ts"], side="right"))   # first open AFTER public
            if d >= self.n - 1 or d < 21:
                drop("outside the price window"); continue
            k = d - 1
            if not (np.isfinite(s["c"][k]) and np.isfinite(s["o"][d]) and np.isfinite(s["c"][d])):
                drop("no price at entry"); continue
            if not (s["raw"][k] >= MIN_PRICE and s["dv"][k] >= MIN_DVOL):
                drop(f"untradable (price < ${MIN_PRICE:g} or 20d $vol < ${MIN_DVOL / 1e6:g}M)"); continue
            vol = s["vol"][k]
            dec = int((vol > self.cuts[d]).sum()) if np.isfinite(vol) and np.isfinite(self.cuts[d]).all() else -1
            e = dict(r)
            e.update({"entry_day": self.days[d].date().isoformat(), "ts_open": self.open_ts[d],
                      "ts_close": self.close_ts[d], "ts_prev_close": self.close_ts[k], "vol_20d": vol,
                      "vol_decile": dec,
                      "gap": s["o"][d] / s["c"][k] - 1 - (self.so[d] / self.sc[k] - 1),     # known at the open
                      "react": s["c"][d] / s["c"][k] - 1 - (self.sc[d] / self.sc[k] - 1)})  # known at the close
            xj = self.day_index(r[exit_col]) if exit_col and pd.notna(r.get(exit_col)) else None
            for en in ENTRIES:
                P, sP = (s["o"][d], self.so[d]) if en == "open" else (s["c"][d], self.sc[d])
                for h in HORIZONS:
                    j = d + h
                    ok = j < self.n and np.isfinite(s["c"][j])
                    ex = s["c"][j] / P - 1 - (self.sc[j] / sP - 1) if ok else np.nan
                    e[f"ex_{en}_{h}"] = ex
                    e[f"vm_{en}_{h}"] = ex - self.bench[(en, h)][d, dec] if ok and dec >= 0 else np.nan
                if exit_col:
                    ok = xj is not None and (xj > d or (xj == d and en == "open")) and np.isfinite(s["c"][xj])
                    ex = s["c"][xj] / P - 1 - (self.sc[xj] / sP - 1) if ok else np.nan
                    e[f"ex_{en}_x"] = ex
                    if ok and dec >= 0:
                        PP = self.O[d] if en == "open" else self.C[d]
                        u = self.C[xj] / PP - 1 - (self.sc[xj] / sP - 1)
                        e[f"vm_{en}_x"] = ex - np.nanmean(np.where(self.dec[d] == dec, u, np.nan))
                    else:
                        e[f"vm_{en}_x"] = np.nan
            out.append(e)
        df = pd.DataFrame(out)
        if len(df):
            check_no_lookahead(df)
        return df, drops


def check_no_lookahead(df, feature_ts=None):
    """Entries strictly after the event was public; vol/filters from the close before the open; any
    study feature (column -> its timestamp column) strictly before the OPEN entry."""
    bad = []
    if (df["ts_open"] <= df["public_ts"]).any():
        bad.append(f"{int((df['ts_open'] <= df['public_ts']).sum())} open entries not after public_ts")
    if (df["ts_close"] <= df["public_ts"]).any():
        bad.append("close entries not after public_ts")
    if (df["ts_prev_close"] >= df["ts_open"]).any():
        bad.append("filter/vol data not before the open")
    for feat, tcol in (feature_ts or {}).items():
        late = df[feat].notna() & ~(df[tcol] < df["ts_open"])
        if late.any():
            bad.append(f"{feat}: {int(late.sum())} values not known before the open entry")
    assert not bad, "look-ahead check failed: " + "; ".join(bad)


# ------------------------------------------------------------------ statistics
def _p(k, n):
    return binomtest(int(k), int(n), 0.5, alternative="greater").pvalue if n else np.nan


def evaluate(study, df, groups, horizons=HORIZONS, entries=ENTRIES, label=None):
    """groups: {name: fn(df, entry) -> bool mask}. ALL is added as the baseline (vs cash).
    Returns a DataFrame with one row per group x entry x horizon."""
    df = df.copy()
    df["q"] = pd.PeriodIndex(pd.to_datetime(df["entry_day"]), freq="Q")
    groups = {ALL: lambda d, e: pd.Series(True, index=d.index), **groups}
    rows = []
    for en in entries:
        for h in horizons:
            col, vcol = f"ex_{en}_{h}", f"vm_{en}_{h}"
            if col not in df:
                continue
            d = df[df[col].notna()]
            if d.empty:
                continue
            base_q = d.groupby("q")[col].mean()
            for g, fn in groups.items():
                sel = d[fn(d, en).fillna(False).astype(bool)]
                if sel.empty:
                    continue
                net = sel[col] - COST
                gq = sel.groupby("q")[col].agg(["mean", "count"])
                gq = gq[gq["count"] >= MIN_Q_EVENTS]
                beat = int((gq["mean"] - COST > 0).sum()) if g == ALL else \
                    int((gq["mean"] > base_q.reindex(gq.index)).sum())
                v = sel[vcol].dropna()
                vq = sel.dropna(subset=[vcol]).groupby("q")[vcol].agg(["mean", "count"])
                vq = vq[vq["count"] >= MIN_Q_EVENTS]
                vpos = int((vq["mean"] > 0).sum())
                nq, nv = len(gq), len(vq)
                r = {"study": study, "subset": label or "", "group": g, "entry": en, "horizon": str(h),
                     "n": len(sel), "hit_net": float((net > 0).mean()), "median_net": float(net.median()),
                     "mean_net": float(net.mean()), "q_beat": beat, "q_n": nq, "p_beat": _p(beat, nq),
                     "vm_n": len(v), "vm_hit": float((v > 0).mean()) if len(v) else np.nan,
                     "vm_median": float(v.median()) if len(v) else np.nan,
                     "vm_mean": float(v.mean()) if len(v) else np.nan, "vm_q_pos": vpos, "vm_q_n": nv,
                     "p_vm": _p(vpos, nv)}
                r["passes"] = bool(nq >= MIN_QUARTERS and beat >= CONSISTENT * nq and nv >= MIN_QUARTERS
                                   and vpos >= CONSISTENT * nv and r["median_net"] > 0 and r["mean_net"] > 0)
                rows.append(r)
    return pd.DataFrame(rows)


def pct(x, w=7):
    return f"{'-':>{w}}" if pd.isna(x) else f"{x * 100:+{w - 1}.2f}%"


def print_results(res, title):
    """Compact per-entry/horizon tables."""
    if res.empty:
        print(f"{title}: no results"); return
    print(f"\n##### {title}")
    print(f"net = excess vs SPY minus {COST:.1%}; 'q beat' = quarters (>= {MIN_Q_EVENTS} events) where the group "
          f"mean beat the study baseline (baseline row: beat cash); vm = minus same-day equal-vol-decile S&P 1500 "
          f"stocks; 'vm q>0' = quarters with a positive vm mean; PASS = both >= {CONSISTENT:.0%} of >= "
          f"{MIN_QUARTERS} quarters and net mean & median > 0")
    for (sub, en, h), g in res.groupby(["subset", "entry", "horizon"], sort=False):
        hz = "to exit date" if h == "x" else f"+{h}d"
        print(f"--- {(sub + ' | ') if sub else ''}entry: {'first open after public' if en == 'open' else 'close of that day'}"
              f", exit {hz}")
        print(f"  {'group':<34}{'n':>6}{'hit':>5}{'median':>8}{'mean':>8}{'q beat':>8}{'p':>5} |"
              f"{'vm hit':>7}{'vm med':>8}{'vm mean':>8}{'vm q>0':>8}{'p':>5}")
        for r in g.itertuples():
            qb = f"{r.q_beat}/{r.q_n}" if r.q_n else "-"
            vq = f"{r.vm_q_pos}/{r.vm_q_n}" if r.vm_q_n else "-"
            pb = f"{r.p_beat:.2f}" if r.q_n else "-"
            pv = f"{r.p_vm:.2f}" if r.vm_q_n else "-"
            vh = f"{r.vm_hit * 100:.0f}%" if pd.notna(r.vm_hit) else "-"
            print(f"  {r.group[:34]:<34}{r.n:>6}{r.hit_net * 100:>4.0f}%{pct(r.median_net, 8)}{pct(r.mean_net, 8)}"
                  f"{qb:>8}{pb:>5} |{vh:>7}{pct(r.vm_median, 8)}{pct(r.vm_mean, 8)}{vq:>8}{pv:>5}"
                  f"{'  PASS' if r.passes else ''}")


def save_results(res, name):
    path = DATA / f"results_{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, index=False)
    n_pass = int(res["passes"].sum()) if len(res) else 0
    print(f"\n{name}: {len(res)} group x entry x horizon combinations tested, {n_pass} PASS -> {path}")
    return path


def universe_market():
    uni = universe()
    return uni, Market(uni["ticker"].tolist())
