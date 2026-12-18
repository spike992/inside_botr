"""Post-earnings drift: after the first-day reaction, does the move keep going?

    python drift.py                   # uses data/events.csv + cached prices from collect.py
    python drift.py --all-quarters    # every quarter with data, not just the 13 walk-forward test quarters

Entry: the CLOSE of the first trading day after the report (the reaction day: the report day for BMO, the
next trading day for AMC). Assumes a fill at that close (market-on-close), with the reaction known at it.
Exit: +3/+5/+10/+20 trading days later. Return: stock total return (Adj Close) minus SPY over the same span.

Groups: EPS surprise (<0, 0-5%, 5-15%, >15%), first-day reaction = reaction-day excess return vs SPY
(<-5%, -5-0%, 0-5%, >5%), and surprise >5% AND reaction >3%. Per group: n, hit rate, median and mean excess
return net of a 0.3% round trip (long), and in how many quarters the group's mean beat the baseline (all
events, same quarter, same entry rule).

Volatility control: big reactions are mostly volatile stocks, and volatile stocks earned more on average in
this sample, so a raw 'drift' can be a volatility tilt. Each event is compared with equally volatile events
in the same quarter: excess return minus the mean of the other events in the same quarter and the same
volatility decile. Volatility = std of daily returns over the 20 days ending at the entry close (includes
the reaction day, known at entry). Pre-event volatility (vol_20d, ends before the report) is shown as a
second check.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import common as C
from common import COST

H = (3, 5, 10, 20)
FIRST_Q = pd.Period("2023Q4", "Q")            # the 13 walk-forward test quarters of train.py: 2023Q4..2026Q4
MIN_Q_EVENTS = 5                              # a group needs >= 5 events in a quarter for it to count


def load_prices(sym, start):
    path = C.DATA / "prices" / f"{sym}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import collect                            # only for tickers whose price file is missing (yfinance)
    return collect.prices(sym, start)


def build(ev):
    spy = load_prices("SPY", None)
    days = spy.index
    s_adj = spy["Adj Close"]
    out, missing = [], []
    for sym, g in ev.groupby("ticker"):
        try:
            px = load_prices(sym, str((days[0]).date()))
        except Exception as e:                # noqa: BLE001
            missing.append(f"{sym}: {e}"); continue
        adj = px["Adj Close"].reindex(days)
        ret = adj.pct_change(fill_method=None)
        for r in g.itertuples():
            i0 = days.searchsorted(pd.Timestamp(r.entry_date))   # close before the report
            i = i0 + 1                                             # reaction day close = drift entry
            if i0 >= len(days) or days[i0] != pd.Timestamp(r.entry_date) or i >= len(days) \
                    or np.isnan(adj.iloc[i]) or np.isnan(adj.iloc[i0]):
                continue
            e = {"ticker": sym, "entry_date": days[i].date().isoformat(), "surprise": r.post_surprise,
                 "react": (adj.iloc[i] / adj.iloc[i0] - 1) - (s_adj.iloc[i] / s_adj.iloc[i0] - 1),
                 "vol_post": ret.iloc[i - 19:i + 1].std(), "vol_pre": r.vol_20d}
            for h in H:
                j = i + h
                e[f"x{h}"] = ((adj.iloc[j] / adj.iloc[i] - 1) - (s_adj.iloc[j] / s_adj.iloc[i] - 1)
                              if j < len(days) and not np.isnan(adj.iloc[j]) else np.nan)
            out.append(e)
    return pd.DataFrame(out), missing


GROUPS = {
    "surprise < 0%":        lambda d: d.surprise < 0,
    "surprise 0-5%":        lambda d: (d.surprise >= 0) & (d.surprise <= 5),
    "surprise 5-15%":       lambda d: (d.surprise > 5) & (d.surprise <= 15),
    "surprise > 15%":       lambda d: d.surprise > 15,
    "reaction < -5%":       lambda d: d.react < -0.05,
    "reaction -5-0%":       lambda d: (d.react >= -0.05) & (d.react < 0),
    "reaction 0-5%":        lambda d: (d.react >= 0) & (d.react <= 0.05),
    "reaction > 5%":        lambda d: d.react > 0.05,
    "surp >5% & react >3%": lambda d: (d.surprise > 5) & (d.react > 0.03),
}


def vol_adjust(d, col, vol):
    """col minus the leave-one-out mean of the same quarter x volatility decile."""
    d = d[d[col].notna() & d[vol].notna()].copy()
    d["vd"] = d.groupby("q")[vol].transform(lambda v: pd.qcut(v.rank(method="first"), 10, labels=False))
    g = d.groupby(["q", "vd"])[col]
    s, n = g.transform("sum"), g.transform("count")
    d["adj"] = (d[col] - (s - d[col]) / (n - 1)).where(n > 1)
    return d[d["adj"].notna()]


def quarters_beaten(sel, base_by_q, col):
    """(beaten, counted): quarters where the group mean beat the baseline mean (>= MIN_Q_EVENTS events)."""
    gq = sel.groupby("q")[col].agg(["mean", "count"])
    gq = gq[gq["count"] >= MIN_Q_EVENTS]
    beat = int((gq["mean"] > base_by_q.reindex(gq.index)).sum())
    return beat, len(gq)


def pct(x):
    return "     -" if pd.isna(x) else f"{x * 100:+6.2f}%"


def sign_p(k, n):
    return binomtest(k, n, 0.5, alternative="greater").pvalue if n else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all-quarters", action="store_true")
    a = ap.parse_args()
    ev = pd.read_csv(C.EVENTS_CSV)
    d, missing = build(ev)
    d["q"] = pd.PeriodIndex(pd.to_datetime(d["entry_date"]), freq="Q")
    if not a.all_quarters:
        d = d[d["q"] >= FIRST_Q]
    nq = d["q"].nunique()
    print(f"{len(d)} drift entries from {d['ticker'].nunique()} tickers, {d['entry_date'].min()} .. "
          f"{d['entry_date'].max()}, {nq} quarters ({d['q'].min()}..{d['q'].max()})"
          + (f"; no prices for {len(missing)}: {missing[:3]}" if missing else ""))
    print(f"entry = close of the first trading day after the report; returns = excess vs SPY; net = minus "
          f"{COST:.1%} round trip (long); 'q beat' = quarters where the group mean beat buy-every-event "
          f"(quarters with >= {MIN_Q_EVENTS} group events); p = one-sided sign test.\n")
    rows = []
    for h in H:
        col = f"x{h}"
        dh = d[d[col].notna()]
        base_q = dh.groupby("q")[col].mean()
        adj_post = vol_adjust(dh, col, "vol_post")
        adj_pre = vol_adjust(dh, col, "vol_pre")
        print(f"=== +{h} trading days after the reaction close")
        print(f"{'group':<22}{'n':>6}{'hit net':>8}{'med net':>9}{'mean net':>9}{'q beat':>8}{'p':>6}   |"
              f" vs equally volatile:{'hit':>5}{'median':>8}{'mean':>8}{'q >0':>7}{'p':>6}  pre-vol mean")
        groups = {"ALL (baseline)": lambda x: pd.Series(True, index=x.index), **GROUPS}
        for name, f in groups.items():
            sel = dh[f(dh)]
            net = sel[col] - COST
            k, n = quarters_beaten(sel, base_q, col) if name != "ALL (baseline)" else (0, 0)
            ap_ = adj_post[f(adj_post)]
            apre = adj_pre[f(adj_pre)]
            aq = ap_.groupby("q")["adj"].agg(["mean", "count"])
            aq = aq[aq["count"] >= MIN_Q_EVENTS]
            ka, na = int((aq["mean"] > 0).sum()), len(aq)
            r = {"horizon": h, "group": name, "n": len(sel), "hit_net": (net > 0).mean(),
                 "median_net": net.median(), "mean_net": net.mean(), "q_beat": k, "q_n": n, "p": sign_p(k, n),
                 "vol_hit": (ap_["adj"] > 0).mean(), "vol_median": ap_["adj"].median(),
                 "vol_mean": ap_["adj"].mean(), "vol_q_pos": ka, "vol_q_n": na, "vol_p": sign_p(ka, na),
                 "prevol_mean": apre["adj"].mean()}
            rows.append(r)
            qb = f"{k}/{n}" if n else "-"
            ps = f"{r['p']:.2f}" if n else "-"
            print(f"{name:<22}{len(sel):>6}{r['hit_net'] * 100:>7.0f}%{pct(r['median_net']):>9}{pct(r['mean_net']):>9}"
                  f"{qb:>8}{ps:>6}   |{'':>21}"
                  + (f"{r['vol_hit'] * 100:>4.0f}%{pct(r['vol_median']):>8}{pct(r['vol_mean']):>8}"
                     f"{f'{ka}/{na}':>7}{r['vol_p']:>6.2f}  {pct(r['prevol_mean'])}" if name != "ALL (baseline)"
                     else "   (by construction ~0)"))
        print()
    res = pd.DataFrame(rows)
    res.to_csv(C.DATA / "drift_results.csv", index=False)

    # verdict: a group 'drifts' if, net of costs, it beats the baseline in >= 70% of quarters with a positive
    # median AND keeps a positive mean vs equally volatile stocks in >= 70% of quarters
    g = res[res.group != "ALL (baseline)"].copy()
    g["raw_ok"] = (g.q_n > 0) & (g.q_beat >= 0.7 * g.q_n) & (g.median_net > 0) & (g.mean_net > 0)
    g["vol_ok"] = (g.vol_q_n > 0) & (g.vol_q_pos >= 0.7 * g.vol_q_n) & (g.vol_mean > 0) & (g.vol_median > 0)
    g["neg_ok"] = (g.vol_q_n > 0) & (g.vol_q_pos <= 0.3 * g.vol_q_n) & (g.vol_mean < 0) & (g.vol_median < 0)
    print("=== summary (70% of quarters; tested", len(g), "group x horizon combinations)")
    both = g[g.raw_ok & g.vol_ok]
    raw_only = g[g.raw_ok & ~g.vol_ok]
    neg = g[g.neg_ok]
    if both.empty:
        print("No group shows long drift that is consistent BOTH vs the baseline after costs AND vs equally "
              "volatile stocks.")
    else:
        print("Long drift that survives costs and the volatility control: " + "; ".join(
            f"{r.group} +{r.horizon}d (net mean {pct(r.mean_net)}, median {pct(r.median_net)}, beat baseline "
            f"{r.q_beat}/{r.q_n}q; vs equal-vol mean {pct(r.vol_mean)}, positive {r.vol_q_pos}/{r.vol_q_n}q)"
            for r in both.itertuples()))
    if not raw_only.empty:
        print("Beat the baseline after costs but NOT vs equally volatile stocks (volatility tilt): " + ", ".join(
            f"{r.group} +{r.horizon}d" for r in raw_only.itertuples()))
    if not neg.empty:
        print("Consistent NEGATIVE drift vs equally volatile stocks (short side; costs not deducted here): "
              + "; ".join(f"{r.group} +{r.horizon}d (mean {pct(r.vol_mean)}, negative "
                          f"{r.vol_q_n - r.vol_q_pos}/{r.vol_q_n}q)" for r in neg.itertuples()))
    print(f"Details: {C.DATA / 'drift_results.csv'}")


if __name__ == "__main__":
    main()
