"""S&P 500 / 400 / 600 additions over the last ~5 years.

    python index_adds.py [--years 5]

Source: the Wikipedia change tables ("Historical components of the S&P 500", and the S&P 400 / 600 list
pages). The effective date is in the table. The announcement date is taken from the row's citations: the
newest date in a cited source (S&P DJI press releases, news) that is BEFORE the effective date and at most
60 days earlier ('Retrieved'/'Archived' dates ignored). Rows without such a date are effective-date-only
and analysed separately.

Two event types per addition:
  announcement: public = end of the announcement day (S&P announces after the close; date only), entry at
                the next open / that day's close; exits at +1..+20 days and 'x' = the close of the last
                trading day BEFORE the effective date (the index funds' rebalancing close).
  effective:    entry at the effective date's open / close (the change is pre-announced); exits +1..+20.
Groups: by index, and 'migration' (also removed from another S&P index within +-10 days, e.g. 400 -> 500)
vs 'new to the S&P 1500'.
"""
import argparse
import io
import re

import numpy as np
import pandas as pd

import framework as F

PAGES = {"sp500": "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500",
         "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
         "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_RES = [re.compile(rf"\b(?:{MONTHS}) \d{{1,2}}, \d{{4}}\b"), re.compile(rf"\b\d{{1,2}} (?:{MONTHS}) \d{{4}}\b"),
            re.compile(r"\b20\d\d-\d\d-\d\d\b")]
ANN_MAX_DAYS = 60


def ref_texts(html):
    """{cite_note id: citation text without retrieval/archive dates}."""
    out = {}
    for m in re.finditer(r'<li[^>]*id="(cite_note-[^"]+)"[^>]*>(.*?)</li>', html, re.S):
        t = re.sub(r"<[^>]+>", " ", m.group(2))
        t = re.sub(r"(Retrieved|Archived from the original on|archived on|Accessed)[^.]*\.?", " ", t)
        out[m.group(1)] = re.sub(r"\s+", " ", t)
    return out


def dates_in(text):
    out = []
    for rx in DATE_RES:
        for s in rx.findall(text):
            try:
                out.append(pd.Timestamp(s).normalize())
            except ValueError:
                pass
    return out


def changes(idx, url):
    html = F.web_get(url, F.DATA / "wiki" / f"changes_{idx}.html")
    refs = ref_texts(html)
    # turn each citation marker into text so read_html keeps it in the (rowspan-expanded) cells
    marked = re.sub(r'<sup[^>]*class="[^"]*reference[^"]*"[^>]*>.*?href="#(cite_note-[^"]+)".*?</sup>',
                    r" [[\1]] ", html, flags=re.S)
    tabs = [t for t in pd.read_html(io.StringIO(marked)) if isinstance(t.columns, pd.MultiIndex)
            and any("Added" in str(c[0]) for c in t.columns)]
    if not tabs:
        raise RuntimeError(f"{idx}: no change table found")
    t = tabs[0]
    t.columns = [" ".join(dict.fromkeys(map(str, c))).strip() for c in t.columns]
    dcol = next(c for c in t.columns if "Date" in c)
    rows = []
    for r in t.to_dict("records"):
        eff = pd.to_datetime(re.sub(r"\[\[.*?\]\]", "", str(r[dcol])).strip(), errors="coerce")
        if pd.isna(eff):
            continue
        cell = " ".join(str(v) for v in r.values())
        ids = re.findall(r"\[\[(cite_note-[^\]]+)\]\]", cell)
        cands = [d for i in ids for d in dates_in(refs.get(i, "")) + dates_in(i.replace("-", " "))]
        cands += [pd.Timestamp(x) for i in ids for x in re.findall(r"(20\d{6})", i)
                  if pd.notna(pd.to_datetime(x, format="%Y%m%d", errors="coerce"))]
        cands = [d for d in cands if eff - pd.Timedelta(days=ANN_MAX_DAYS) <= d < eff]
        clean = lambda v: "" if pd.isna(v) else re.sub(r"\[\[.*?\]\]", "", str(v)).strip()
        rows.append({"index": idx, "effective": eff.normalize(),
                     "added": clean(r.get("Added Ticker", "")).upper().replace(".", "-"),
                     "removed": clean(r.get("Removed Ticker", "")).upper().replace(".", "-"),
                     "reason": clean(r.get("Reason", ""))[:160],
                     "announced": max(cands) if cands else pd.NaT})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=float, default=5)
    a = ap.parse_args()
    ch = pd.concat([changes(i, u) for i, u in PAGES.items()], ignore_index=True)
    cut = pd.Timestamp.now().normalize() - pd.Timedelta(days=int(a.years * 365.25))
    ch = ch[(ch["effective"] >= cut) & (ch["effective"] <= pd.Timestamp.now())]
    rename = ch["reason"].str.contains(r"renamed to|rebrand|ticker change|symbol change|name change|now trad|"
                                       r"under (?:the )?symbol", case=False, regex=True) \
        & ~ch["reason"].str.contains("acquired", case=False)
    print(f"ignored {int(rename.sum())} rows that are renames / ticker changes, not additions")
    adds = ch[ch["added"].str.fullmatch(r"[A-Z][A-Z0-9-]{0,6}") & (ch["added"] != "NAN") & ~rename].copy()
    # migration: the added ticker left another S&P index within +-10 days
    rem = ch[ch["removed"] != ""][["index", "removed", "effective"]]
    def migrated(r):
        x = rem[(rem["removed"] == r["added"]) & (rem["index"] != r["index"])
                & ((rem["effective"] - r["effective"]).abs() <= pd.Timedelta(days=10))]
        return x["index"].iloc[0] if len(x) else ""
    adds["from_index"] = adds.apply(migrated, axis=1)
    adds = adds.drop_duplicates(["index", "added", "effective"])
    n_ann = adds["announced"].notna().sum()
    print(f"{len(adds)} additions since {cut.date()} ({adds['index'].value_counts().to_dict()}); announcement date "
          f"found for {n_ann} ({n_ann / len(adds):.0%}), effective-date-only {len(adds) - n_ann}; "
          f"migrations {int((adds['from_index'] != '').sum())}")
    lead = (adds["effective"] - adds["announced"]).dt.days.dropna()
    print(f"announcement -> effective: median {lead.median():.0f} calendar days (p10 {lead.quantile(.1):.0f}, "
          f"p90 {lead.quantile(.9):.0f})")
    adds.to_csv(F.DATA / "index_changes.csv", index=False)

    uni = F.universe()
    m = F.Market(uni["ticker"].tolist())
    F.fetch_prices(adds["added"].tolist(), label="added tickers")
    no_px = sorted({t for t in adds["added"] if m.series(t) is None})
    print(f"no price history (renamed / acquired / delisted since): {len(no_px)} of {adds['added'].nunique()} "
          f"tickers - survivorship: these additions are missing")

    def rebal_day(eff):
        i = m.days.searchsorted(eff)               # first trading day >= effective; rebalance = the day before
        return m.days[i - 1] if 0 < i <= m.n else pd.NaT

    base = lambda d, e: pd.Series(True, index=d.index)
    by_idx = {f"S&P {k[2:]} adds": (lambda k: lambda d, e: d["index"] == k)(k) for k in PAGES}
    mig = {"migration from another S&P index": lambda d, e: d["from_index"] != "",
           "new to the S&P 1500": lambda d, e: d["from_index"] == ""}
    groups = {**by_idx, **mig}

    ann = adds[adds["announced"].notna()].copy()
    ann["ticker"] = ann["added"]
    ann["public_ts"] = [F.et_ts(d, 23, 59, 59) for d in ann["announced"]]
    ann["rebal_day"] = ann["effective"].map(rebal_day)
    da, drops_a = m.measure(ann, exit_col="rebal_day")
    eff = adds.copy()
    eff["ticker"] = eff["added"]
    eff["public_ts"] = [F.et_ts(d, 0, 0) for d in eff["effective"]]
    de, drops_e = m.measure(eff)
    print(f"measured: announcement events {len(da)} (dropped {drops_a}); effective events {len(de)} "
          f"(dropped {drops_e})")
    da.to_csv(F.DATA / "index_adds_announcement_events.csv", index=False)
    de.to_csv(F.DATA / "index_adds_effective_events.csv", index=False)

    res = pd.concat([
        F.evaluate("index adds", da, groups, horizons=(*F.HORIZONS, "x"), label="announcement (x = to rebalance close)"),
        F.evaluate("index adds", de[de["announced"].notna()], groups, label="effective date, announcement known"),
        F.evaluate("index adds", de[de["announced"].isna()], groups, label="effective date, effective-date-only"),
    ], ignore_index=True)
    F.print_results(res, "S&P index additions (Wikipedia change tables)")
    F.save_results(res, "index_adds")


if __name__ == "__main__":
    main()
