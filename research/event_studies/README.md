# Event studies

Research only. Nothing here is imported by `bot.py`. These studies reuse the `research/earnings_model`
framework:
- local caches,
- the SEC rate limit (≤ 8 requests/s with `SEC_USER_AGENT`) and the `data.sec.gov` DNS workaround,
- quarters as the unit of consistency,
- a 0.3% round-trip cost,
- volatility-matched comparisons and look-ahead assertions.

```
pip install -r ../earnings_model/requirements.txt
# once: S&P 600 earnings events via the earnings_model collector, into data/sp600_earnings/
#   (cd ../earnings_model; EARNINGS_DATA_DIR=../event_studies/data/sp600_earnings python -c
#    "import sys,collect; collect.WIKI={'sp600':'https://en.wikipedia.org/wiki/List_of_S%26P_600_companies'};
#     sys.argv=['collect.py']; collect.main()")
python small_caps.py      # needs ../earnings_model/data/events.csv too (S&P 400 comparison)
python eightk.py
python index_adds.py
python fda.py             # uses index_adds' change tables for point-in-time S&P 1500 membership
python summary.py         # one table across all studies
```

## Common method (`framework.py`)
- **Public time.** Each event gets the moment it became public:
  - 8-K: the EDGAR acceptance time.
  - Earnings: BMO just before the open; AMC just after the close.
  - Date-only sources (FDA, S&P announcements): the end of that day.
- **Entries.** (a) The first regular open strictly after the public time. (b) The close of that same day.
  Both entries exit at the close +1, +3, +5, +10 or +20 trading days after the entry day.
- **Returns.** Total return (Adj Close; the open uses the same day's adjustment factor) minus SPY over the
  same span.
- **Tradability filter**, applied at the close before the entry day: raw price ≥ $3 and 20-day average
  dollar volume ≥ $1M.
- **Vol-matched (vm).** The event's return minus the mean return of S&P 1500 stocks in the same 20-day
  volatility decile, entered and exited on the same days. This controls for volatility and for the market
  on those exact days.
- **Per group:** n, net hit rate, net median and mean, quarters beating the study's baseline (all events
  of the study; the baseline row is compared with cash), and the vm statistics with quarter counts and a
  one-sided sign-test p.
- **PASS** requires all of the following:
  - ≥ 70% of at least 6 counted quarters beat the baseline;
  - ≥ 70% of at least 6 counted quarters beat the vol-matched stocks;
  - net median > 0 and net mean > 0.
  A quarter counts only if the group has ≥ 5 events in it.
- `summary.py` reports the number of combinations tested and a rough number of passes expected by chance.
- **Look-ahead.** `check_no_lookahead` asserts that both entries come after the public time and that
  filter and volatility data end before the open. Gap and first-day-reaction groups use the auction price
  that the trade itself uses (MOO/MOC proxy).

## Studies
- **small_caps.py.** S&P 600 earnings events, with S&P 400 for comparison.
  - The pre-report models from `train.py` (purged walk-forward by quarter), entry at the close before the
    report.
  - Post-report surprise, first-move and combo groups with both entries.
  - A **size check** for the model groups: compare with earnings events of the same quarter, the same
    dollar-volume quintile and similar past earnings-day moves.
- **eightk.py.**
  - Source: EDGAR quarterly `form.gz` (`form.idx`), with item numbers and acceptance times from the
    submissions records. Filings missing there fall back to their own header.
  - A random sample of 60 headers is fetched as a check.
  - Same-day filings of one company are merged.
  - Item groups other than 2.02 exclude filings that also contain 2.02.
- **index_adds.py.**
  - Source: Wikipedia change tables. Announcement dates come from the citations' dates, so rows without
    one are effective-date-only and analysed separately.
  - Windows: announcement → the rebalancing close before the effective date (`x`), and effective
    date → +1…+20.
- **fda.py.**
  - Source: openFDA drugs@fda NDA/BLA approvals (original approvals and efficacy supplements), mapped from
    sponsor name to a listed ticker. `data/fda_sponsor_map.csv` holds the mapping for review.
  - S&P 1500 membership is taken as of the approval date. Using today's membership leaked: biotechs that
    rallied after an approval and joined later.

## Caveats (survivorship and data)
- **Universes are today's index members** for earnings and 8-Ks. Companies that dropped out are missing.
  These are often the losers and often small, so this bias is largest in exactly the small/illiquid names
  the pre-report models favour.
- **Index additions and FDA** depend on tickers that still trade. Acquired, renamed and delisted
  companies have no yfinance prices and are missing; the counts are printed.
- **Wikipedia change tables** are community-maintained. The current S&P 500 change history lives on
  "Historical components of the S&P 500".
- **FDA action dates are date-only.** Unmapped sponsors include private companies, foreign-only listings
  and subsidiaries without an alias.
- **Costs.** 0.3% round trip is optimistic for the least liquid S&P 600 names.
- **Overlapping events** in one quarter are not independent, so the quarter counts overstate the
  evidence.
