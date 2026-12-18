# Earnings-reaction research

This tool tests whether the stock reaction after an earnings report can be predicted from public data
available before the report. It runs on its own and nothing in `bot.py` imports it.

```
pip install -r requirements.txt
python collect.py                 # S&P 500 + S&P 400, last 4 years -> data/events.csv (cached, re-runs are fast)
python collect.py --limit 50      # quick random sample
python train.py                   # walk-forward test + summary
```

Settings are read from `../../.env`:
- `SEC_USER_AGENT` is required for SEC XBRL growth and share counts.
- `FINNHUB_KEY` is optional. It fills in BMO/AMC timing when yfinance has only a date.

## Event and labels
- **Entry**: the close before the report. For a BMO report this is the previous trading day's close; for
  an AMC report it is the same day's close.
- **Labels**: total return (Adj Close) from the entry close to the close +1, +3 and +5 trading days later,
  minus SPY's return over the same span.
- Only reports with a known BMO or AMC time are used. Reports during market hours, or with an unknown
  time, are skipped and written to `data/skipped.csv`.

## Features, each with a timestamp that must be earlier than the entry close
| feature | source | timestamp |
|---|---|---|
| beat rate and average surprise over the previous 8 reports | yfinance earnings dates | when each prior report became public |
| mean and std of the 1-day reaction over the previous 8 reports | prices | each prior reaction's exit close |
| 5d/20d return vs SPY, 20d volatility, 20d dollar volume | prices | the close **before** the entry day |
| log market cap | raw close x SEC `dei` shares outstanding | the filing date of the share count |
| YoY revenue / EPS growth | SEC XBRL (`vendor/day_trader/facts.py`) | the filing date; only facts filed before the entry day are used, so later restatements cannot leak in |
| peer read-through: median surprise and 1d reaction of same-sector companies that reported in the previous 45 days | other events | the peer's report time / exit close |
| sector | Wikipedia (current GICS) | **not verifiable** |

`common.check_no_lookahead` checks every non-null feature against its timestamp column. Both scripts
stop if any feature is dated at or after its event's entry.

## Walk-forward
- Events are grouped into calendar quarters by entry date.
- For each test quarter, the models train on every event whose label exit was before the quarter
  started. This purges events that overlap the test period.
- Models: logistic regression (median impute + scale + one-hot sector) and gradient boosting.
- Metrics:
  - AUC.
  - Top 10% / top 20% by score within the quarter: hit rate, median and mean excess return.
  - A "strict" version where the score threshold comes from the training set.
  - All compared with buying every event, gross and net of 0.3% round-trip cost.
- **Consistent** means all of these hold:
  - the bucket's mean and median beat the baseline in at least 70% of test quarters;
  - the pooled net mean is above zero;
  - the median net excess is above zero.

## Post-earnings drift (`drift.py`)
`python drift.py` reuses `data/events.csv` and the cached prices. It only downloads a ticker's prices if
its file is missing.
- **Entry:** the close of the first trading day after the report, so after the initial reaction.
- **Exit:** +3, +5, +10 or +20 trading days later. Returns are excess vs SPY.
- **Groups:**
  - EPS surprise: <0, 0–5%, 5–15%, >15%.
  - First-day excess reaction: <−5%, −5–0%, 0–5%, >5%.
  - Surprise >5% AND reaction >3%.
- **Reported per group:** n, hit rate, median and mean net of 0.3%, and how many quarters it beat
  buy-every-event.
- **Volatility control:** each event is compared with the other events in the same quarter and the same
  decile of 20-day volatility at entry (this window includes the reaction day). Pre-event volatility is
  shown as a second check.
- **Output:** `data/drift_results.csv`.

## Caveats
- **Survivorship bias.** The universe is today's index members. Companies that dropped out are missing.
- **Sector** is the current classification.
- **yfinance EPS estimate and surprise** come from one vendor snapshot. The estimate is the final
  consensus before the report, which is fine for history features. Note that `post_surprise` is the
  event's own surprise. It is kept for analysis only and is never a feature.
- **Price data.**
  - Close-to-close only. Overnight gaps at the open and early-close days are not modelled.
  - Adj Close includes dividends.
  - yfinance can revise past adjusted prices.
- **Market cap** is set to NaN when it is implausible: below $200M, or daily turnover above 10% of the
  cap. This mainly affects multi-class reporters like BRK, where the SEC share count is Class A but the
  price is Class B. Missing `dei` share counts also leave it NaN (for example XOM).
- **Volatility tilt.** A top bucket can beat the baseline on mean return even with AUC near 0.5. This
  happens when the model simply picks volatile stocks: over 2023–2026 the highest-vol decile had higher
  mean excess returns but the same hit rate. Always compare hit rate and median, not just the mean.
- **DNS.** On some networks `data.sec.gov` does not resolve. `collect.py` falls back to its CNAME
  (`www.sec.gov.edgekey.net`).
