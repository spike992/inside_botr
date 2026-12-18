"""8-K event study by item type for current S&P 1500 members, last 3 years.

    python eightk.py [--years 3]

Filings: EDGAR quarterly full-index form.idx (form.gz) -> every 8-K (not 8-K/A) of the universe's CIKs.
Item numbers and acceptance time: from each company's EDGAR submissions record (data.sec.gov), which carries
the same fields as the filing header; filings missing there are read from the filing's own header
(<accession>-index-headers.html), and a random sample of headers is fetched to verify the two agree.

Public = the EDGAR acceptance time (filings are disseminated on acceptance). Entry (a) = first regular open
after it, (b) = the close of that day. Several 8-Ks of one company with the same entry day are merged
(items combined). Groups: 1.01 material agreement, 2.01 acquisition/disposition completed, 2.02 results of
operations (earnings), 7.01/8.01 Reg FD / other events, 5.02 executive/director changes. Except for the
2.02 group, filings that also contain 2.02 are excluded so the group isn't earnings in disguise.
"""
import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import framework as F

ITEM_TEXT = {"Entry into a Material Definitive Agreement": "1.01",
             "Completion of Acquisition or Disposition of Assets": "2.01",
             "Results of Operations and Financial Condition": "2.02",
             "Departure of Directors or Certain Officers; Election of Directors; Appointment of Certain Officers; "
             "Compensatory Arrangements of Certain Officers": "5.02",
             "Regulation FD Disclosure": "7.01", "Other Events": "8.01",
             "Financial Statements and Exhibits": "9.01"}


def quarters(start):
    q = pd.Period(start, "Q")
    while q <= pd.Period(pd.Timestamp.now(), "Q"):
        yield q
        q += 1


def form_index(q):
    """[(cik10, date, accession)] of 8-K filings in one quarterly form index."""
    cur = q == pd.Period(pd.Timestamp.now(), "Q")
    tag = f"_{pd.Timestamp.now().date()}" if cur else ""             # the current quarter grows daily
    base = f"https://www.sec.gov/Archives/edgar/full-index/{q.year}/QTR{q.quarter}/"
    try:
        raw = F.sec_get(base + "form.gz", F.DATA / "edgar" / f"form_{q}{tag}.gz")
        import gzip
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
    except Exception:                                                 # noqa: BLE001
        raw = F.sec_get(base + "form.idx", F.DATA / "edgar" / f"form_{q}{tag}.idx")
    out = []
    for line in raw.decode("latin-1").splitlines():
        if not line.startswith("8-K "):
            continue
        p = line.split()
        if p[0] != "8-K" or len(p) < 5:
            continue
        acc = p[-1].rsplit("/", 1)[-1].replace(".txt", "")
        out.append((f"{int(p[-3]):010d}", p[-2], acc))
    return out


def submissions(cik, start):
    """{accession: (acceptance UTC epoch, items list)} from the EDGAR submissions record (+ older pages)."""
    path = F.DATA / "edgar" / "submissions" / f"CIK{cik}.json"
    j = json.loads(F.sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json", path))
    tables = [j["filings"]["recent"]]
    for f in j["filings"].get("files", []):
        if f.get("filingTo", "0") >= start:
            tables.append(json.loads(F.sec_get(f"https://data.sec.gov/submissions/{f['name']}",
                                               F.DATA / "edgar" / "submissions" / f["name"])))
    out = {}
    for t in tables:
        for acc, form, acc_dt, items in zip(t["accessionNumber"], t["form"], t["acceptanceDateTime"], t["items"]):
            if form == "8-K" and acc_dt:
                out[acc] = (pd.Timestamp(acc_dt).timestamp(),                  # true UTC (checked vs headers)
                            [i for i in str(items).split(",") if i])
    return out


def header(cik, acc):
    """(acceptance UTC epoch, items) from the filing's header (acceptance time there is Eastern)."""
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{acc}-index-headers.html"
    h = F.sec_get(url, F.DATA / "edgar" / "headers" / f"{acc}.html").decode("latin-1")
    m = re.search(r"ACCEPTANCE-DATETIME(?:>|&gt;)\s*(\d{14})", h)
    ts = pd.Timestamp(m.group(1), tz=F.TZ).timestamp() if m else np.nan
    items = re.findall(r"ITEMS(?:>|&gt;)\s*(\d+\.\d+)", h)
    if not items:
        items = [ITEM_TEXT[t.strip()] for t in re.findall(r"ITEM INFORMATION:\s*([^\n<]+)", h)
                 if t.strip() in ITEM_TEXT]
    return ts, items


def has(item, exclude_202=True):
    items = item if isinstance(item, (list, tuple)) else (item,)
    return lambda d, e: d["items"].map(lambda s: any(i in s for i in items) and
                                       (not exclude_202 or "2.02" not in s))


GROUPS = {"1.01 material agreement": has("1.01"),
          "2.01 acquisition/disposition done": has("2.01"),
          "2.02 earnings": has("2.02", exclude_202=False),
          "7.01/8.01 other events": has(("7.01", "8.01")),
          "5.02 executive changes": has("5.02")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=float, default=3)
    a = ap.parse_args()
    start = (pd.Timestamp.now().normalize() - pd.Timedelta(days=int(a.years * 365.25))).date().isoformat()
    uni = F.universe()
    tick = F.sec_tickers()
    cik2t = {}
    for t in uni["ticker"]:
        if t in tick:
            cik2t.setdefault(tick[t][0], t)                # dual-class: keep the first listed member ticker
    print(f"8-K study: {len(cik2t)} of {len(uni)} S&P 1500 tickers mapped to a CIK; filings since {start}")

    filings = []
    for q in quarters(start):
        rows = [r for r in form_index(q) if r[0] in cik2t and r[1] >= start]
        filings += rows
        print(f"  {q}: {len(rows)} 8-Ks")
    print(f"{len(filings)} 8-K filings in form.idx; reading submissions records ({len(cik2t)} companies)...")
    subs = {}
    with ThreadPoolExecutor(4) as ex:
        for cik, res in zip(cik2t, ex.map(lambda c: _safe(submissions, c, start), cik2t)):
            subs[cik] = res or {}

    rows, from_header = [], 0
    missing = [(c, acc) for c, _, acc in filings if acc not in subs.get(c, {})]
    hdr = {}
    if missing:
        print(f"  {len(missing)} filings not in submissions records -> reading their headers")
        with ThreadPoolExecutor(4) as ex:
            for (c, acc), res in zip(missing, ex.map(lambda x: _safe(header, *x), missing)):
                hdr[acc] = res
    for c, day, acc in filings:
        ts, items = subs.get(c, {}).get(acc) or hdr.get(acc) or (np.nan, [])
        from_header += acc not in subs.get(c, {})
        if not np.isfinite(ts) or not items:
            continue
        rows.append({"ticker": cik2t[c], "cik": c, "accession": acc, "filed": day, "public_ts": ts,
                     "items": ",".join(sorted(set(items)))})
    ev = pd.DataFrame(rows)
    print(f"{len(ev)} filings with acceptance time + items ({from_header} from headers)")

    # verify the submissions-record fields against the filing headers on a random sample
    sample = random.Random(7).sample([r for r in rows if r["accession"] not in hdr], min(60, len(rows)))
    agree_t = agree_i = 0
    for r in sample:
        ts, items = header(r["cik"], r["accession"])
        agree_t += abs(ts - r["public_ts"]) <= 60
        agree_i += set(items) == set(r["items"].split(","))
    print(f"header check on {len(sample)} random filings: acceptance time agrees {agree_t}/{len(sample)}, "
          f"items agree {agree_i}/{len(sample)}")

    m = F.Market(uni["ticker"].tolist())
    df, drops = m.measure(ev)
    # merge 8-Ks of the same company entering on the same day
    agg = {c: "first" for c in df.columns if c not in ("ticker", "entry_day", "items", "accession")}
    agg.update({"items": lambda s: ",".join(sorted(set(",".join(s).split(",")))), "accession": "count"})
    df = df.groupby(["ticker", "entry_day"], as_index=False).agg(agg).rename(columns={"accession": "n_filings"})
    t = pd.to_datetime(df["public_ts"], unit="s", utc=True).dt.tz_convert(F.TZ)
    mins = t.dt.hour * 60 + t.dt.minute
    df["when"] = np.where(mins < 570, "pre-market", np.where(mins < 960, "market hours", "after close"))
    print(f"{len(df)} events after merging same-day filings; dropped: {drops}")
    print("timing of acceptance: " + ", ".join(f"{k} {v}" for k, v in df["when"].value_counts().items()))
    df.to_csv(F.DATA / "eightk_events.csv", index=False)
    res = F.evaluate("8-K items", df, GROUPS)
    F.print_results(res, "8-K filings by item (S&P 1500, current members)")
    F.save_results(res, "eightk")


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:                                            # noqa: BLE001
        print(f"  warning: {fn.__name__}{a[:2]}: {e}")
        return None


if __name__ == "__main__":
    main()
