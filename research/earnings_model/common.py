"""Shared definitions for the earnings-reaction study: paths, the feature registry (each feature with the
column that holds the timestamp it became known), and the no-look-ahead check used by collect.py and
train.py. Research only: nothing here is imported by bot.py."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # the repo (for vendor/day_trader)
DATA = Path(os.getenv("EARNINGS_DATA_DIR", HERE / "data"))
EVENTS_CSV = DATA / "events.csv"
SKIPPED_CSV = DATA / "skipped.csv"
TZ = "America/New_York"
HORIZONS = (1, 3, 5)                        # trading days after the entry close
COST = 0.003                                # 0.3% round trip

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# feature -> timestamp column (UTC epoch seconds of the moment the input data was public).
# None = the timestamp can't be verified (reported by check_no_lookahead()).
FEATURES = {
    "beat_rate_8q": "ts_hist",          # share of the previous <= 8 reports that beat the EPS estimate
    "avg_surprise_8q": "ts_hist",       # mean EPS surprise % of those reports
    "n_prior_reports": "ts_hist",
    "react_mean_8q": "ts_react",        # mean / std of the previous <= 8 one-day excess reactions
    "react_std_8q": "ts_react",
    "ret_5d_vs_spy": "ts_px",           # into the event, ending at the close BEFORE the entry day
    "ret_20d_vs_spy": "ts_px",
    "vol_20d": "ts_px",                 # std of daily returns, 20 days
    "dollar_vol_20d": "ts_px",          # log10 of the mean daily $ volume, 20 days
    "log_mktcap": "ts_mcap",            # log10(raw close x SEC-reported shares outstanding)
    "rev_yoy": "ts_xbrl",               # latest quarter in SEC XBRL filed before the entry day
    "eps_yoy": "ts_xbrl",
    "peer_surprise_med": "ts_peer_surprise",   # same-sector reports in the 45 days before the entry
    "peer_react_med": "ts_peer_react",
    "n_peers": "ts_peer_surprise",
    "sector": None,                     # current GICS sector (Wikipedia): no point-in-time history
}
NUMERIC = [f for f in FEATURES if f != "sector"]
CATEGORICAL = ["sector"]
LABELS = {h: f"ex_ret_{h}d" for h in HORIZONS}
EXIT_TS = {h: f"ts_exit_{h}d" for h in HORIZONS}


def check_no_lookahead(df, strict=True):
    """Every non-missing feature value must have a timestamp strictly before the event's entry timestamp.
    Returns (problems, unverifiable). With strict=True, raises AssertionError on any problem."""
    problems, unverifiable = [], []
    for feat, tcol in FEATURES.items():
        if feat not in df.columns:
            continue
        has = df[feat].notna()
        if tcol is None:
            unverifiable.append(feat)
            continue
        ts = df[tcol]
        missing_ts = has & ts.isna()
        late = has & ts.notna() & ~(ts < df["ts_entry"])
        if missing_ts.any():
            problems.append(f"{feat}: {int(missing_ts.sum())} values without a timestamp ({tcol})")
        if late.any():
            ex = df.loc[late, ["ticker", "report_date"]].head(3).to_dict("records")
            problems.append(f"{feat}: {int(late.sum())} values with {tcol} >= entry time, e.g. {ex}")
    for h, col in EXIT_TS.items():           # labels must end after the entry (sanity)
        if col in df.columns:
            bad = df[col].notna() & ~(df[col] > df["ts_entry"])
            if bad.any():
                problems.append(f"label {h}d: {int(bad.sum())} exits not after the entry")
    bad = df["ts_report"].notna() & ~(df["ts_entry"] < df["ts_report"])
    if bad.any():
        problems.append(f"{int(bad.sum())} events whose entry is not before the report")
    if strict:
        assert not problems, "look-ahead check failed:\n  " + "\n  ".join(problems)
    return problems, unverifiable


def et_close_ts(day, hour=16):
    """UTC epoch of `day` at 16:00 New York time (the regular close; early closes are not modelled)."""
    return pd.Timestamp(f"{pd.Timestamp(day).date()} {hour:02d}:00", tz=TZ).timestamp()


def safe_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan
