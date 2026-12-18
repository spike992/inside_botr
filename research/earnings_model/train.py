"""Walk-forward test: are earnings reactions predictable from pre-event data?

    python train.py                        # uses data/events.csv from collect.py
    python train.py --min-train-quarters 4 --min-train-events 300

For every horizon (+1/+3/+5 trading days) and every test quarter: train on all events whose label was
already known before the quarter started (exit close < quarter start: no overlap with the test period),
score the quarter's events, then roll forward one quarter. Models: logistic regression and gradient
boosting (scikit-learn), target = excess return vs SPY > 0.

Reported per horizon and model: AUC, and for the top 10% / top 20% scored events of each test quarter
the hit rate (excess > 0) and median / mean excess return, against the baseline "buy every event", gross
and net of a 0.3% round-trip cost. "Top x%" ranks events within the test quarter (uses the scores of
that quarter's events, never their labels); a stricter variant uses a score threshold fixed from the
training set instead. Then feature importances, and a short verdict.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import common as C
from common import NUMERIC, CATEGORICAL, LABELS, EXIT_TS, HORIZONS, COST, TZ

warnings.filterwarnings("ignore", category=UserWarning)
BUCKETS = (0.10, 0.20)
CONSISTENT_SHARE = 0.70          # top bucket must beat the baseline in >= 70% of test quarters


def models():
    lr_pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    gb_pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),            # HistGradientBoosting handles missing values itself
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    return {
        "logistic": Pipeline([("pre", lr_pre), ("m", LogisticRegression(C=0.1, max_iter=3000))]),
        "gboost": Pipeline([("pre", gb_pre), ("m", HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40, l2_regularization=1.0,
            random_state=0))]),
    }


def stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0, "hit": np.nan, "median": np.nan, "mean": np.nan}
    return {"n": len(x), "hit": float((x > 0).mean()), "median": float(np.median(x)), "mean": float(x.mean())}


def walk_forward(df, h, min_q, min_n, min_test=20):
    y_col, exit_col = LABELS[h], EXIT_TS[h]
    d = df[df[y_col].notna()].copy()
    d["y"] = (d[y_col] > 0).astype(int)
    quarters = sorted(d["quarter"].unique())
    rows, preds = [], []
    for q in quarters:
        q_start = pd.Timestamp(q.start_time, tz=TZ).timestamp()
        train = d[d[exit_col] < q_start]                      # label fully known before the test quarter
        test = d[d["quarter"] == q]
        if train["quarter"].nunique() < min_q or len(train) < min_n or len(test) < min_test or train["y"].nunique() < 2:
            continue
        base = stats(test[y_col])
        for name, model in models().items():
            model.fit(train[NUMERIC + CATEGORICAL], train["y"])
            s = model.predict_proba(test[NUMERIC + CATEGORICAL])[:, 1]
            s_train = model.predict_proba(train[NUMERIC + CATEGORICAL])[:, 1]
            auc = roc_auc_score(test["y"], s) if test["y"].nunique() == 2 else np.nan
            r = {"horizon": h, "model": name, "quarter": str(q), "n_train": len(train), "n_test": len(test),
                 "auc": auc, **{f"base_{k}": v for k, v in base.items()}}
            for b in BUCKETS:
                k = max(1, int(round(b * len(s))))                                   # rank within quarter
                order = np.lexsort((np.random.default_rng(0).random(len(s)), -s))    # ties broken at random
                top = test[y_col].values[order[:k]]
                strict = test[y_col].values[s >= np.quantile(s_train, 1 - b)]        # threshold from training
                for k, v in stats(top).items():
                    r[f"top{int(b * 100)}_{k}"] = v
                for k, v in stats(strict).items():
                    r[f"strict{int(b * 100)}_{k}"] = v
            rows.append(r)
            preds.append(pd.DataFrame({"horizon": h, "model": name, "quarter": str(q), "score": s,
                                       "y": test["y"].values, "ex_ret": test[y_col].values}))
    return pd.DataFrame(rows), (pd.concat(preds) if preds else pd.DataFrame())


def summarize(res, preds):
    """One line per horizon x model x bucket, plus whether it beats the baseline consistently after costs."""
    out = []
    for (h, m), g in res.groupby(["horizon", "model"]):
        p = preds[(preds.horizon == h) & (preds.model == m)]
        pooled_auc = roc_auc_score(p["y"], p["score"]) if p["y"].nunique() == 2 else np.nan
        for kind in ("top", "strict"):
            for b in BUCKETS:
                pre = f"{kind}{int(b * 100)}"
                ok = g[g[f"{pre}_n"] > 0]
                if ok.empty:
                    continue
                w = ok[f"{pre}_n"]
                mean = np.average(ok[f"{pre}_mean"], weights=w)
                med_of_q = ok[f"{pre}_median"].median()
                hit = np.average(ok[f"{pre}_hit"], weights=w)
                beat_mean = int((ok[f"{pre}_mean"] > ok["base_mean"]).sum())
                beat_med = int((ok[f"{pre}_median"] > ok["base_median"]).sum())
                nq = len(ok)
                base_mean = np.average(g["base_mean"], weights=g["base_n"])
                consistent = (beat_mean / nq >= CONSISTENT_SHARE and beat_med / nq >= CONSISTENT_SHARE
                              and mean - COST > 0 and med_of_q - COST > 0)
                out.append({"horizon": f"+{h}d", "model": m, "bucket": f"{kind} {int(b * 100)}%",
                            "quarters": nq, "auc_mean": g["auc"].mean(), "auc_pooled": pooled_auc,
                            "n": int(w.sum()), "hit": hit, "median": med_of_q, "mean": mean,
                            "net_mean": mean - COST, "base_mean": base_mean, "base_net": base_mean - COST,
                            "q_beat_mean": f"{beat_mean}/{nq}", "q_beat_median": f"{beat_med}/{nq}",
                            "sign_p": binomtest(beat_mean, nq, 0.5, alternative="greater").pvalue,
                            "consistent": consistent})
    return pd.DataFrame(out)


def importances(df, h, holdout_q=4):
    """Logistic: standardized coefficients (fit on everything). Gradient boosting: permutation importance
    (AUC drop) on the last `holdout_q` quarters, trained on events whose labels were known before them."""
    y_col, exit_col = LABELS[h], EXIT_TS[h]
    d = df[df[y_col].notna()].copy()
    d["y"] = (d[y_col] > 0).astype(int)
    qs = sorted(d["quarter"].unique())
    if len(qs) <= holdout_q + 2:
        return None, None
    cut = pd.Timestamp(qs[-holdout_q].start_time, tz=TZ).timestamp()
    train, test = d[d[exit_col] < cut], d[d["quarter"] >= qs[-holdout_q]]
    lr = models()["logistic"].fit(d[NUMERIC + CATEGORICAL], d["y"])
    names = lr.named_steps["pre"].get_feature_names_out()
    coef = pd.Series(lr.named_steps["m"].coef_[0], index=[n.split("__", 1)[1] for n in names])
    coef = coef[[c for c in coef.index if not c.startswith("missingindicator")]]
    gb = models()["gboost"].fit(train[NUMERIC + CATEGORICAL], train["y"])
    pi = permutation_importance(gb, test[NUMERIC + CATEGORICAL], test["y"], scoring="roc_auc", n_repeats=5,
                                random_state=0)
    perm = pd.Series(pi.importances_mean, index=NUMERIC + CATEGORICAL)
    return coef.reindex(coef.abs().sort_values(ascending=False).index), perm.sort_values(ascending=False)


def pct(x):
    return "    -" if pd.isna(x) else f"{x * 100:+5.2f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--min-train-quarters", type=int, default=4)
    ap.add_argument("--min-train-events", type=int, default=300)
    ap.add_argument("--min-test-events", type=int, default=20, help="skip test quarters with fewer events")
    a = ap.parse_args()
    df = pd.read_csv(C.EVENTS_CSV)
    problems, unverifiable = C.check_no_lookahead(df, strict=True)
    print(f"{len(df)} events, {df['ticker'].nunique()} tickers, {df['entry_date'].min()} .. {df['entry_date'].max()}")
    print("look-ahead check passed: every feature timestamp is strictly before its event's entry (16:00 ET close "
          "before the report).")
    print(f"not verifiable (no point-in-time timestamp): {', '.join(unverifiable)} - current GICS sector; also "
          "the universe is today's index members (survivorship bias)\n")
    df["sector"] = df["sector"].fillna("Unknown")
    df["quarter"] = pd.PeriodIndex(pd.to_datetime(df["entry_date"]), freq="Q")
    allres, allpreds = [], []
    for h in HORIZONS:
        res, preds = walk_forward(df, h, a.min_train_quarters, a.min_train_events, a.min_test_events)
        if res.empty:
            print(f"+{h}d: not enough history for a walk-forward test "
                  f"(need {a.min_train_quarters} training quarters / {a.min_train_events} events)")
            continue
        allres.append(res); allpreds.append(preds)
    if not allres:
        raise SystemExit("nothing to evaluate - collect more data")
    res, preds = pd.concat(allres), pd.concat(allpreds)
    res.to_csv(C.DATA / "results_by_quarter.csv", index=False)
    summ = summarize(res, preds)
    summ.to_csv(C.DATA / "results_summary.csv", index=False)

    # per-quarter view of the main buckets
    for h in sorted(res["horizon"].unique()):
        print(f"=== +{h} trading day(s): excess return vs SPY per test quarter (gross; cost {COST:.1%} round trip)")
        print(f"{'quarter':<8}{'n':>5}{'base mean':>10}{'base hit':>9}  " + "  ".join(
            f"{m[:8] + ' AUC':>13}{'top10 mean':>11}{'top20 mean':>11}" for m in models()))
        g = res[res.horizon == h]
        for q, gq in g.groupby("quarter"):
            first = gq.iloc[0]
            line = f"{q:<8}{int(first.base_n):>5}{pct(first.base_mean):>10}{first.base_hit * 100:>8.0f}%  "
            for m in models():
                r = gq[gq.model == m]
                if r.empty:
                    continue
                r = r.iloc[0]
                line += f"{(f'{r.auc:.3f}' if pd.notna(r.auc) else '-'):>13}{pct(r.top10_mean):>11}{pct(r.top20_mean):>11}  "
            print(line)
        print()

    print("=== pooled over all test quarters")
    print(f"{'hz':<4}{'model':<9}{'bucket':<11}{'AUC':>6}{'n':>6}{'hit':>6}{'median':>8}{'mean':>8}{'net':>8}"
          f"{'base':>8}{'base net':>9}{'q>base':>8}{'p':>6}  consistent")
    for r in summ.itertuples():
        print(f"{r.horizon:<4}{r.model:<9}{r.bucket:<11}{r.auc_pooled:>6.3f}{r.n:>6}{r.hit * 100:>5.0f}%"
              f"{pct(r.median):>8}{pct(r.mean):>8}{pct(r.net_mean):>8}{pct(r.base_mean):>8}{pct(r.base_net):>9}"
              f"{r.q_beat_mean:>8}{r.sign_p:>6.2f}  {'YES' if r.consistent else 'no'}")
    print("median = median over test quarters of the bucket's median excess return; mean = event-weighted; "
          "net = minus 0.3%; q>base = quarters where the bucket's mean beat buy-every-event; p = one-sided sign "
          "test of that count.\n")

    h_imp = 1 if 1 in res["horizon"].values else res["horizon"].min()
    coef, perm = importances(df, h_imp)
    if coef is not None:
        print(f"=== feature importance (+{h_imp}d)")
        print("logistic regression, standardized coefficients (fit on all events; + = more likely to beat SPY):")
        print("  " + ", ".join(f"{k} {v:+.3f}" for k, v in coef.head(12).items()))
        print("gradient boosting, permutation importance = AUC drop on the last 4 quarters (<= 0: no signal):")
        print("  " + ", ".join(f"{k} {v:+.4f}" for k, v in perm.items()))
        print()

    print("=== summary")
    winners = summ[summ.consistent & (summ.bucket.str.startswith("top"))]
    strict_ok = summ[summ.consistent & (summ.bucket.str.startswith("strict"))]
    best = summ[summ.bucket.str.startswith("top")].sort_values("net_mean", ascending=False).iloc[0]
    auc_best = summ.groupby(["horizon", "model"])["auc_pooled"].first()
    print(f"Out-of-sample AUC ranges {auc_best.min():.3f} .. {auc_best.max():.3f} (0.5 = no skill).")
    print(f"Buying every event: mean excess {pct(summ.base_mean.min())} .. {pct(summ.base_mean.max())} by horizon "
          f"(net of costs {pct(summ.base_net.min())} .. {pct(summ.base_net.max())}).")
    if winners.empty and not strict_ok.empty:
        print("MIXED: within-quarter top buckets are not consistent, but with thresholds fixed from training: "
              + "; ".join(f"{r.model} {r.bucket} {r.horizon} (net {pct(r.net_mean)}, beat baseline "
                          f"{r.q_beat_mean} quarters, sign-test p={r.sign_p:.2f})" for r in strict_ok.itertuples()))
        print(f"  {len(summ)} combinations were tested, so treat a single pass as a lead, not a result.")
    elif winners.empty:
        print(f"NO: no model's top bucket beat buy-every-event in >= {CONSISTENT_SHARE:.0%} of test quarters AND "
              f"kept a positive mean and median excess return after {COST:.1%} costs.")
    else:
        print("YES for: " + "; ".join(f"{r.model} {r.bucket} {r.horizon} (net {pct(r.net_mean)}, beat baseline "
                                       f"{r.q_beat_mean} quarters, sign-test p={r.sign_p:.2f})"
                                       for r in winners.itertuples()))
        print("  with fixed thresholds from training: " + ("holds for " + ", ".join(
            f"{r.model} {r.bucket} {r.horizon}" for r in strict_ok.itertuples()) if not strict_ok.empty
            else "does NOT hold (the within-quarter ranking result may not be tradable as is)"))
    print(f"Best top bucket: {best.model} {best.bucket} {best.horizon}: net mean {pct(best.net_mean)}, beat the "
          f"baseline in {best.q_beat_mean} quarters (p={best.sign_p:.2f}).")
    print(f"Details: {C.DATA / 'results_by_quarter.csv'}, {C.DATA / 'results_summary.csv'}")


if __name__ == "__main__":
    main()
