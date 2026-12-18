"""One summary table across all event studies (reads data/results_*.csv).

    python summary.py

PASS (per group x entry x horizon): in >= 70% of >= 6 counted quarters the group's mean beat the study's
baseline (for the baseline row itself: beat cash after costs) AND beat same-day equal-volatility stocks, and
the net-of-cost (0.3% round trip) median and mean excess return vs SPY are both positive.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom

import framework as F

STUDIES = {"small_caps": "Earnings, S&P 600 vs S&P 400 (pre-report model + post-report)",
           "eightk": "8-K filings by item, S&P 1500",
           "index_adds": "S&P 500/400/600 additions",
           "fda": "FDA approvals (openFDA), listed sponsors"}
CAVEATS = {
    "small_caps": "current index members only (companies that left the S&P 600/400 - often the losers - are "
                  "missing); sector is today's",
    "eightk": "current S&P 1500 members only; CIK->ticker from today's SEC list (dual classes: first member ticker)",
    "index_adds": "additions whose ticker no longer trades (acquired/renamed/delisted) have no prices and are "
                  "missing; Wikipedia tables are community-maintained; announcement dates from citations",
    "fda": "only sponsors still listed today can be mapped (acquired/delisted biotechs missing); private/foreign "
           "sponsors unmapped; action date only (time of day unknown -> next open)",
}


def chance_pass_rate(q):
    """Rough chance of a PASS for a no-edge group with q counted quarters, assuming independent quarters and
    independent criteria (they are positively correlated, so this understates false passes)."""
    k = int(np.ceil(F.CONSISTENT * q))
    p = binom.sf(k - 1, q, 0.5)
    return p * p * 0.5


def main():
    frames = []
    for name in STUDIES:
        p = F.DATA / f"results_{name}.csv"
        if p.exists():
            frames.append(pd.read_csv(p, dtype={"horizon": str}).assign(file=name))
        else:
            print(f"(missing {p.name}: run {name}.py)")
    if not frames:
        raise SystemExit("no results yet")
    r = pd.concat(frames, ignore_index=True)
    r["subset"] = r["subset"].fillna("")
    r["vm_share"] = r["vm_q_pos"] / r["vm_q_n"].replace(0, np.nan)
    r["beat_share"] = r["q_beat"] / r["q_n"].replace(0, np.nan)
    print("=" * 140)
    print("SUMMARY: does any group beat BOTH the baseline and equal-volatility stocks in >= 70% of quarters, after "
          "0.3% costs, with a positive median?")
    print("=" * 140)
    print(f"{'study':<44}{'tested':>7}{'PASS':>6}{'~chance':>8}  best group by consistency (entry, horizon): "
          "n, net median/mean, q beat, vm mean, vm q>0")
    total, total_pass, total_chance = 0, 0, 0.0
    for name, title in STUDIES.items():
        g = r[r["file"] == name]
        if g.empty:
            continue
        chance = sum(chance_pass_rate(q) for q in g["q_n"].clip(lower=F.MIN_QUARTERS))
        total += len(g); total_pass += int(g["passes"].sum()); total_chance += chance
        cand = g[(g["q_n"] >= F.MIN_QUARTERS) & (g["vm_q_n"] >= F.MIN_QUARTERS)]
        cand = cand.assign(score=cand[["beat_share", "vm_share"]].min(axis=1)).sort_values(
            ["passes", "score", "vm_mean"], ascending=False)
        if len(cand):
            b = cand.iloc[0]
            hz = "to rebal." if b.horizon == "x" else f"+{b.horizon}d"
            best = (f"{(b.subset + ': ') if b.subset else ''}{b.group} ({b.entry}, {hz}): n {b.n}, "
                    f"{b.median_net * 100:+.2f}%/{b.mean_net * 100:+.2f}%, {b.q_beat}/{b.q_n}, "
                    f"vm {b.vm_mean * 100:+.2f}%, {b.vm_q_pos}/{b.vm_q_n}")
        else:
            best = "-"
        print(f"{title[:43]:<44}{len(g):>7}{int(g['passes'].sum()):>6}{chance:>8.1f}  {best}")
    print(f"{'TOTAL':<44}{total:>7}{total_pass:>6}{total_chance:>8.1f}")
    print("~chance = rough number of PASSes expected with no edge at all (independence assumed; real rate is "
          "higher because horizons/entries/groups overlap)\n")
    passes = r[r["passes"]]
    if passes.empty:
        print("No group passes in any study.")
    else:
        print("PASSING groups:")
        for b in passes.itertuples():
            hz = "to rebalance close" if b.horizon == "x" else f"+{b.horizon}d"
            print(f"  [{STUDIES[b.file]}] {(b.subset + ': ') if b.subset else ''}{b.group} | entry {b.entry}, {hz} | "
                  f"n {b.n}, hit {b.hit_net:.0%}, net median {b.median_net * 100:+.2f}%, mean {b.mean_net * 100:+.2f}%, "
                  f"beat baseline {b.q_beat}/{b.q_n} (p {b.p_beat:.2f}); vs equal-vol mean {b.vm_mean * 100:+.2f}%, "
                  f"median {b.vm_median * 100:+.2f}%, positive {b.vm_q_pos}/{b.vm_q_n} (p {b.p_vm:.2f})"
                  + (f"\n      size check (vs earnings events of the same size quintile & event risk): mean "
                     f"{b.size_mean * 100:+.2f}%, median {b.size_median * 100:+.2f}%, hit {b.size_hit:.0%}, positive "
                     f"{int(b.size_q_pos)}/{int(b.size_q_n)} quarters"
                     if "size_mean" in r and pd.notna(getattr(b, "size_mean", np.nan)) else ""))
        same = passes.groupby(["file", "subset", "group", "entry"]).size()
        print(f"  {len(passes)} passes from {len(same)} distinct group/entry pairs; a real effect should pass at "
              f"neighbouring horizons and for both entries, and survive a later out-of-sample period.")
    print("\nSurvivorship / data caveats:")
    for k, v in CAVEATS.items():
        print(f"  - {STUDIES[k]}: {v}")
    print("  - all: prices from yfinance (Adj Close, may be revised); opens are regular-session opens, the gap/first-day "
          "reaction groups assume fills in the opening/closing auction at that price; overlapping events in the same "
          "quarter are not independent, so per-quarter counts overstate the evidence.")


if __name__ == "__main__":
    main()
