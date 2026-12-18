"""Earnings on S&P 600 small caps (and S&P 400 mid caps for comparison): pre-report model + post-report drift.

    python small_caps.py

Data: S&P 600 events collected by earnings_model/collect.py into data/sp600_earnings/ (run once, see
README); S&P 400 events from earnings_model/data/events.csv. Tradability filter (both parts): raw close
>= $3 and 20-day average dollar volume >= $1M at the close before the entry day.

1. Pre-report model (earnings_model/train.py's models + purged walk-forward by quarter): entry at the close
   before the report, exit +1/+3/+5 days. Groups = each model's top 10% / 20% of each test quarter's events,
   compared with all test-quarter events and with same-day equal-volatility stocks. (The report isn't public
   at this entry, so only the close entry applies.)
2. Post-report: entry at the first open after the report (BMO: that morning; AMC: next morning) and at the
   close of that day; exits +1..+20. Groups: EPS surprise (<0, 0-5%, 5-15%, >15%), first move (open entry:
   the opening gap vs SPY; close entry: the first-day reaction vs SPY) <-5%, -5-0, 0-5%, >5%, and
   surprise >5% AND first move >3%. The gap/reaction is read at the auction the trade uses (MOO/MOC proxy).
"""
import numpy as np
import pandas as pd

import framework as F
import common as EC                      # earnings_model/common.py (feature registry)
import train as ET                       # earnings_model/train.py (models)

SP600_EVENTS = F.DATA / "sp600_earnings" / "events.csv"
MODEL_H = (1, 3, 5)


def load():
    if not SP600_EVENTS.exists():
        raise SystemExit(f"{SP600_EVENTS} missing: collect the S&P 600 events first (see README)")
    e6 = pd.read_csv(SP600_EVENTS)
    e6["index"] = "sp600"
    uni = pd.read_csv(EC.HERE / "data" / "universe.csv")
    e4 = pd.read_csv(EC.EVENTS_CSV).merge(uni[["ticker", "index"]], on="ticker")
    e4 = e4[e4["index"] == "sp400"]
    for d in (e6, e4):
        EC.check_no_lookahead(d, strict=True)
    return {"S&P 600": e6.reset_index(drop=True), "S&P 400": e4.reset_index(drop=True)}


def walk_forward_selections(ev, h, min_q=4, min_n=300, min_test=20):
    """{(model, bucket): set(index)} of the top-scored events per test quarter, plus the tested index set."""
    y, ex = EC.LABELS[h], EC.EXIT_TS[h]
    d = ev[ev[y].notna()].copy()
    d["y"] = (d[y] > 0).astype(int)
    d["sector"] = d["sector"].fillna("Unknown")
    d["quarter"] = pd.PeriodIndex(pd.to_datetime(d["entry_date"]), freq="Q")
    sel, tested, aucs = {}, set(), {}
    X = EC.NUMERIC + EC.CATEGORICAL
    for q in sorted(d["quarter"].unique()):
        q0 = pd.Timestamp(q.start_time, tz=EC.TZ).timestamp()
        tr, te = d[d[ex] < q0], d[d["quarter"] == q]
        if tr["quarter"].nunique() < min_q or len(tr) < min_n or len(te) < min_test or tr["y"].nunique() < 2:
            continue
        tested.update(te.index)
        for name, model in ET.models().items():
            s = model.fit(tr[X], tr["y"]).predict_proba(te[X])[:, 1]
            aucs.setdefault(name, []).append((te["y"].values, s))
            order = np.lexsort((np.random.default_rng(0).random(len(s)), -s))
            for b in (0.10, 0.20):
                sel.setdefault((name, b), set()).update(te.index[order[:max(1, round(b * len(s)))]])
    from sklearn.metrics import roc_auc_score
    auc = {k: roc_auc_score(np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
           for k, v in aucs.items()}
    return sel, tested, auc


def size_check(ev, h, ids, tested):
    """The model's top bucket vs OTHER earnings events of the same quarter, same size quintile (20d dollar
    volume) and same half of past earnings-day move size (react_std_8q): does anything survive once the
    small/illiquid tilt (where survivorship bias concentrates) and event risk are matched?"""
    y = EC.LABELS[h]
    d = ev.loc[sorted(tested)].copy()
    d = d[d[y].notna() & d["dollar_vol_20d"].notna()]
    d["q"] = pd.PeriodIndex(pd.to_datetime(d["entry_date"]), freq="Q")
    d["sz"] = d.groupby("q")["dollar_vol_20d"].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
    d["ev"] = d.groupby(["q", "sz"])["react_std_8q"].transform(
        lambda v: pd.qcut(v.rank(method="first"), 2, labels=False) if v.notna().sum() > 3 else 0)
    g = d.groupby(["q", "sz", "ev"])[y]
    s, n = g.transform("sum"), g.transform("count")
    d["adj"] = d[y] - (s - d[y]) / (n - 1)
    t = d[d.index.isin(ids)]
    qm = t.groupby("q")["adj"].agg(["mean", "count"])
    qm = qm[qm["count"] >= F.MIN_Q_EVENTS]
    return {"n": len(t), "size_mean": t["adj"].mean(), "size_median": t["adj"].median(),
            "size_hit": (t["adj"] > 0).mean(), "size_q_pos": int((qm["mean"] > 0).sum()), "size_q_n": len(qm)}


def main():
    sets = load()
    uni = F.universe()
    m = F.Market(uni["ticker"].tolist())
    F.fetch_prices(pd.concat(sets.values())["ticker"].tolist(), label="earnings tickers")
    results = []
    for label, ev in sets.items():
        print(f"\n=== {label}: {len(ev)} earnings events, {ev['ticker'].nunique()} tickers, "
              f"{ev['entry_date'].min()} .. {ev['entry_date'].max()}")
        # ---- 1. pre-report model: entry = the close of entry_date (the close before the report)
        pre = ev.copy()
        pre["event_id"] = pre.index
        pre["public_ts"] = [F.et_ts(d, 9, 29, 59) for d in pre["entry_date"]]   # -> entry day = entry_date
        mp, drops = m.measure(pre)
        assert (mp["entry_day"] == mp["entry_date"]).all()
        keep = set(mp["event_id"])
        print(f"pre-report: {len(mp)} tradable events (dropped {drops})")
        for h in MODEL_H:
            sel, tested, auc = walk_forward_selections(ev.loc[sorted(keep)], h)
            if not tested:
                print(f"  +{h}d: not enough history for the walk-forward"); continue
            t = mp[mp["event_id"].isin(tested)]
            groups = {f"{name} top {int(b * 100)}% (AUC {auc[name]:.3f})":
                      (lambda ids: lambda d, e: d["event_id"].isin(ids))(ids) for (name, b), ids in sel.items()}
            r = F.evaluate("small caps: pre-report model", t, groups, horizons=(h,), entries=("close",),
                           label=f"{label} pre-report model")
            for (name, b), ids in sel.items():
                c = size_check(ev, h, ids, tested)
                mask = r["group"].str.startswith(f"{name} top {int(b * 100)}%")
                for k, v in c.items():
                    if k != "n":
                        r.loc[mask, k] = v
                pr = r[mask].iloc[0] if mask.any() else None
                if pr is not None and pr["passes"]:
                    print(f"  {label} +{h}d {name} top {int(b * 100)}% PASSES; vs same-size/same-event-risk "
                          f"earnings events: mean {c['size_mean'] * 100:+.2f}%, median {c['size_median'] * 100:+.2f}%, "
                          f"hit {c['size_hit']:.0%}, positive in {c['size_q_pos']}/{c['size_q_n']} quarters")
            results.append(r)
        # ---- 2. post-report entries
        post = ev.copy()
        post["public_ts"] = np.where(post["timing"] == "bmo", post["ts_report"] - 1, post["ts_report"])
        mq, drops = m.measure(post)
        assert (mq["public_ts"] < mq["ts_open"]).all()             # the surprise is known before the open
        print(f"post-report: {len(mq)} tradable events (dropped {drops})")
        mv = lambda d, e: d["gap"] if e == "open" else d["react"]
        s = lambda d: d["post_surprise"]
        groups = {"surprise < 0%": lambda d, e: s(d) < 0,
                  "surprise 0-5%": lambda d, e: (s(d) >= 0) & (s(d) <= 5),
                  "surprise 5-15%": lambda d, e: (s(d) > 5) & (s(d) <= 15),
                  "surprise > 15%": lambda d, e: s(d) > 15,
                  "first move < -5%": lambda d, e: mv(d, e) < -0.05,
                  "first move -5-0%": lambda d, e: (mv(d, e) >= -0.05) & (mv(d, e) < 0),
                  "first move 0-5%": lambda d, e: (mv(d, e) >= 0) & (mv(d, e) <= 0.05),
                  "first move > 5%": lambda d, e: mv(d, e) > 0.05,
                  "surprise >5% & first move >3%": lambda d, e: (s(d) > 5) & (mv(d, e) > 0.03)}
        results.append(F.evaluate("small caps: post-report", mq, groups, label=f"{label} post-report"))
    res = pd.concat(results, ignore_index=True)
    F.print_results(res, "Earnings: S&P 600 small caps vs S&P 400 mid caps "
                         "(first move = opening gap for the open entry, first-day reaction for the close entry)")
    F.save_results(res, "small_caps")


if __name__ == "__main__":
    main()
