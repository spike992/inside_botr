"""FDA approvals (openFDA drugs@fda) for US-listed companies, last ~5 years.

    python fda.py [--years 5]

Events: approved (status AP) NDA/BLA submissions: original applications (ORIG) and efficacy supplements (new
indications), dated by submission_status_date (the FDA action date; DATE ONLY, so the event counts as public
at the end of that day -> entry at the next open). Generic ANDAs are ignored.

Ticker mapping: the application's sponsor name -> SEC company_tickers_exchange.json (current NYSE/Nasdaq/Cboe
listings) by normalised name (abbreviations like PHARMS/LABS expanded, legal suffixes dropped), then a unique
first-two-words match, plus a short list of long-standing subsidiaries (e.g. Janssen -> JNJ). Unmapped
sponsors (private companies, foreign-only listings, companies acquired/delisted since) are reported.
Several approvals of one company on one day are merged.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

import framework as F

API = "https://api.fda.gov/drug/drugsfda.json"
ABBR = {"PHARMS": "PHARMACEUTICALS", "PHARMA": "PHARMACEUTICALS", "PHARM": "PHARMACEUTICALS",
        "LABS": "LABORATORIES", "LAB": "LABORATORIES", "THERAP": "THERAPEUTICS", "THERAPS": "THERAPEUTICS",
        "BIOTHERAPS": "BIOTHERAPEUTICS", "INTL": "INTERNATIONAL", "HLTHCARE": "HEALTHCARE",
        "SCIS": "SCIENCES", "SCI": "SCIENCES", "BIOSCIS": "BIOSCIENCES", "MEDCL": "MEDICAL", "PRODS": "PRODUCTS"}
DROP = {"INC", "CORP", "CORPORATION", "CO", "LLC", "LTD", "LIMITED", "PLC", "SA", "AG", "NV", "LP", "HOLDINGS",
        "HOLDING", "GROUP", "THE", "USA", "US", "AND", "COMPANY", "DE", "NEW", "A", "S", "GMBH", "SUB", "OF"}
ALIASES = {"JANSSEN": "JNJ", "KITE": "GILD", "WYETH": "PFE", "HOSPIRA": "PFE", "E R SQUIBB": "BMY",
           "MERCK SHARP": "MRK", "ORGANON": "OGN", "GENZYME": "SNY", "SANOFI": "SNY", "GLAXO": "GSK",
           "ASTRAZENECA": "AZN", "NOVO NORDISK": "NVO", "NOVARTIS": "NVS", "TAKEDA": "TAK", "ELI LILLY": "LLY",
           "LILLY": "LLY", "BRISTOL MYERS": "BMY", "ABBVIE": "ABBV", "AMGEN": "AMGN", "PFIZER": "PFE",
           "NOVO": "NVO", "VIIV": "GSK", "BAXTER": "BAX", "BEIGENE": "ONC", "TEVA": "TEVA", "MYLAN": "VTRS",
           "VIATRIS": "VTRS", "ALCON": "ALC", "BAUSCH LOMB": "BLCO", "BAUSCH HEALTH": "BHC",
           "FRESENIUS KABI": None}                 # Fresenius Kabi is not Fresenius Medical Care (FMS)
PHARMA_WORDS = re.compile(r"PHARM|THERAP|BIO|MEDIC|HEALTH|SCIENCE|LABORATOR|GENE|ONCO|VACCIN|DRUG|CURE|THERA|RX")
GENERIC = {"INDUSTRIAL", "AMERICAN", "GENERAL", "UNITED", "NATIONAL", "INTERNATIONAL", "PACIFIC", "GLOBAL", "FIRST", "MEDICAL",
           "PHARMACEUTICALS", "LABORATORIES", "THERAPEUTICS", "HEALTHCARE", "HEALTH", "BIOSCIENCES", "SCIENCES",
           "BIOTECH", "BIO", "LIFE", "CARE", "NORTH", "SOUTH", "WESTERN", "EASTERN", "CENTRAL", "ADVANCED",
           "APPLIED", "STRATEGIC", "PRECISION", "NOVEL", "INNOVATIVE", "SPECIALTY", "PREMIER", "CLINICAL"}
LISTED = {"NYSE", "Nasdaq", "CBOE"}


def norm(name):
    t = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("&", " AND "))
    return " ".join(ABBR.get(w, w) for w in t.split() if ABBR.get(w, w) not in DROP)


def fetch(years):
    """Applications with any submission dated in the window (one cached JSON per year)."""
    out = []
    end = pd.Timestamp.now()
    y0 = (end - pd.Timedelta(days=int(years * 365.25))).year
    for y in range(y0, end.year + 1):
        path = F.DATA / "fda" / f"drugsfda_{y}{'_' + str(end.date()) if y == end.year else ''}.json"
        if path.exists():
            out += json.loads(path.read_text())
            continue
        rows, skip = [], 0
        while True:
            txt = F.web_get(API, params={"search": f"submissions.submission_status_date:[{y}0101 TO {y}1231]",
                                         "limit": 1000, "skip": skip})
            j = json.loads(txt) if txt else {"results": [], "meta": {"results": {"total": 0}}}
            rows += j["results"]
            skip += 1000
            if skip >= j["meta"]["results"]["total"] or not j["results"]:
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows))
        out += rows
    return out


def member_at(ev, current):
    """S&P 1500 membership ON the approval date (not today's, which would leak: biotechs that rallied after an
    approval often joined later). Uses the index change tables (index_adds.py): a ticker that entered the
    S&P 1500 (not a move between the three indices) after the date was not a member; one that left after the
    date was. Changes older than the tables (~2012+) are assumed to predate the window."""
    import index_adds as IA
    ch = pd.concat([IA.changes(i, u) for i, u in IA.PAGES.items()], ignore_index=True)
    add = ch[ch["added"] != ""][["added", "index", "effective"]].rename(columns={"added": "t"})
    rem = ch[ch["removed"] != ""][["removed", "index", "effective"]].rename(columns={"removed": "t"})
    pair = add.merge(rem, on="t", suffixes=("_a", "_r"))
    moved = pair[(pair["index_a"] != pair["index_r"]) &
                 ((pair["effective_a"] - pair["effective_r"]).abs() <= pd.Timedelta(days=10))]
    mv = set(zip(moved["t"], moved["effective_a"])) | set(zip(moved["t"], moved["effective_r"]))
    joins = add[[(t, e) not in mv for t, e in zip(add["t"], add["effective"])]]
    leaves = rem[[(t, e) not in mv for t, e in zip(rem["t"], rem["effective"])]]

    def one(t, d):
        j = joins.loc[joins["t"] == t, "effective"]
        l = leaves.loc[leaves["t"] == t, "effective"]
        last_join = j[j <= d].max() if (j <= d).any() else pd.NaT
        last_leave = l[l <= d].max() if (l <= d).any() else pd.NaT
        if pd.notna(last_join) or pd.notna(last_leave):        # an event before d decides
            return pd.notna(last_join) and (pd.isna(last_leave) or last_join > last_leave)
        if (j > d).any() and (l > d).any():                      # only later changes: the first one decides
            return l[l > d].min() < j[j > d].min()
        if (j > d).any():
            return False                                         # joined later -> not a member yet
        if (l > d).any():
            return True                                          # left later -> was a member
        return t in current
    return [one(t, d) for t, d in zip(ev["ticker"], ev["date"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=float, default=5)
    a = ap.parse_args()
    start = pd.Timestamp.now().normalize() - pd.Timedelta(days=int(a.years * 365.25))
    apps = fetch(a.years)
    ev, seen = [], set()
    for x in apps:
        app = x.get("application_number", "")
        if not app.startswith(("NDA", "BLA")):
            continue
        for s in x.get("submissions", []):
            key = (app, s.get("submission_type"), s.get("submission_number"))
            if key in seen or s.get("submission_status") != "AP":
                continue
            d = pd.to_datetime(s.get("submission_status_date"), format="%Y%m%d", errors="coerce")
            if pd.isna(d) or d < start or d > pd.Timestamp.now():
                continue
            orig = s.get("submission_type") == "ORIG"
            eff = s.get("submission_type") == "SUPPL" and s.get("submission_class_code") == "EFFICACY"
            if not (orig or eff):
                continue
            seen.add(key)
            ev.append({"app": app, "sponsor": x.get("sponsor_name", ""), "date": d.normalize(), "orig": orig,
                       "efficacy": eff, "nme": orig and (s.get("submission_class_code") == "TYPE 1"
                                                         or app.startswith("BLA")),
                       "priority": s.get("review_priority") == "PRIORITY"})
    ev = pd.DataFrame(ev)
    print(f"{len(ev)} NDA/BLA approvals since {start.date()} (original {int(ev['orig'].sum())}, of which new "
          f"molecular entity / original BLA {int(ev['nme'].sum())}; efficacy supplements {int(ev['efficacy'].sum())}) "
          f"from {ev['sponsor'].nunique()} sponsors")

    tick = {t: v for t, v in F.sec_tickers().items() if v[2] in LISTED}
    by_name = {}
    for t, (cik, title, exch) in tick.items():
        by_name.setdefault(norm(title), []).append(t)
    two, one = {}, {}
    for n, ts in by_name.items():
        two.setdefault(" ".join(n.split()[:2]), set()).update(ts)
        if n:
            one.setdefault(n.split()[0], set()).update(ts)

    def pick(ts):                                   # prefer the primary listing (shortest ticker, no class suffix)
        return sorted(ts, key=lambda t: ("-" in t, len(t), t))[0]

    def map_sponsor(s):
        n = norm(s)
        for k, v in ALIASES.items():
            if n.startswith(k):
                return v if v and v in tick else None
        if n in by_name:
            return pick(by_name[n])
        k2 = " ".join(n.split()[:2])
        if len(n.split()) >= 2 and k2 in two and len({tick[t][0] for t in two[k2]}) == 1:
            return pick(two[k2])
        w = n.split()[0] if n else ""
        if len(w) >= 5 and w not in GENERIC and w in one and len({tick[t][0] for t in one[w]}) == 1 \
                and PHARMA_WORDS.search(norm(tick[pick(one[w])][1])):
            return pick(one[w])                     # distinctive first word, one listed drug company
        return None

    spons = pd.Series(ev["sponsor"].unique())
    mapping = {s: map_sponsor(s) for s in spons}
    ev["ticker"] = ev["sponsor"].map(mapping)
    n_map = sum(v is not None for v in mapping.values())
    print(f"mapped {n_map}/{len(spons)} sponsors to a listed ticker; {int(ev['ticker'].notna().sum())}/{len(ev)} "
          f"approvals ({ev['ticker'].notna().mean():.0%}); original approvals mapped "
          f"{int(ev.loc[ev['orig'], 'ticker'].notna().sum())}/{int(ev['orig'].sum())}")
    top_un = ev[ev["ticker"].isna()]["sponsor"].value_counts().head(12)
    print("largest unmapped sponsors: " + ", ".join(f"{k} ({v})" for k, v in top_un.items()))
    pd.DataFrame({"sponsor": list(mapping), "ticker": list(mapping.values())}).to_csv(
        F.DATA / "fda_sponsor_map.csv", index=False)

    ev = ev[ev["ticker"].notna()]
    ev = ev.groupby(["ticker", "date"], as_index=False).agg(
        sponsor=("sponsor", "first"), app=("app", ",".join), orig=("orig", "any"), efficacy=("efficacy", "any"),
        nme=("nme", "any"), priority=("priority", "any"))
    ev["public_ts"] = [F.et_ts(d, 23, 59, 59) for d in ev["date"]]
    uni = F.universe()
    ev["in_sp1500"] = member_at(ev, set(uni["ticker"]))
    m = F.Market(uni["ticker"].tolist())
    F.fetch_prices(ev["ticker"].tolist(), label="FDA tickers")
    df, drops = m.measure(ev)
    print(f"measured {len(df)} company-day events ({df['ticker'].nunique()} tickers, "
          f"{int((~df['in_sp1500']).sum())} outside the S&P 1500); dropped {drops}")
    df.to_csv(F.DATA / "fda_events.csv", index=False)
    groups = {"original approval (any)": lambda d, e: d["orig"],
              "new molecular entity / orig BLA": lambda d, e: d["nme"],
              "orig, priority review": lambda d, e: d["orig"] & d["priority"],
              "orig, not S&P 1500 then (small + ADRs)": lambda d, e: d["orig"] & ~d["in_sp1500"],
              "orig, S&P 1500 member then": lambda d, e: d["orig"] & d["in_sp1500"],
              "efficacy supplement only": lambda d, e: d["efficacy"] & ~d["orig"]}
    res = F.evaluate("FDA approvals", df, groups)
    F.print_results(res, "FDA approvals (openFDA drugs@fda, mapped to listed tickers)")
    F.save_results(res, "fda")


if __name__ == "__main__":
    main()
