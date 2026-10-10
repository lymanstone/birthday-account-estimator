"""Number of living children, and frequent warm contact with them, among
HRS respondents aged 65-75, for every available HRS wave.

Usage:
    python -m hrs_children_contact.analysis \
        --rand /path/to/randhrs1992_2022v1.dta \
        --core-dir /path/to/hrs_core_files \
        --out results/

Outputs (in --out):
    children_distribution.csv   share of 65-75 year-olds by # living children, every wave
    contact_by_children.csv     share with frequent warm contact, by # children, LBQ waves
    lbq_crosswalk_used.json     LBQ variables used per year (review against codebooks!)
    report.md                   formatted tables + definitions and caveats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .hrsio import CORE_YEAR_TO_WAVE, WAVE_YEARS, find_lb_files, read_lb, read_rand
from .lbq import build_measures, discover_items, load_crosswalk
from .survey import weighted_proportion

OUTCOMES = ["frequent_warm", "weekly_contact", "warm"]


def child_group(n: pd.Series, top: int) -> pd.Series:
    n = pd.to_numeric(n, errors="coerce")
    n = n.where(n >= 0)
    return n.clip(upper=top)


def group_label(g: float, top: int) -> str:
    return f"{int(g)}+" if g == top else str(int(g))


def wave_sample(rand: pd.DataFrame, w: int, age_min: int, age_max: int) -> pd.DataFrame:
    """Per-wave analysis frame over ALL RAND rows (domain flags mark the sample)."""
    age = pd.to_numeric(rand.get(f"r{w}agey_b"), errors="coerce")
    wt = pd.to_numeric(rand.get(f"r{w}wtresp"), errors="coerce").fillna(0)
    if f"r{w}wtr_nh" in rand:  # nursing-home residents get a separate weight (2000+)
        nh = pd.to_numeric(rand[f"r{w}wtr_nh"], errors="coerce").fillna(0)
        wt = wt.where(wt > 0, nh)
    inw = pd.to_numeric(rand.get(f"inw{w}"), errors="coerce") == 1
    return pd.DataFrame({
        "hhidpn": rand["hhidpn"],
        "strata": rand["raestrat"],
        "psu": rand["raehsamp"],
        "weight": wt,
        "nkids": pd.to_numeric(rand.get(f"h{w}child"), errors="coerce"),
        "in_age": inw & age.between(age_min, age_max),
    })


def estimate_children_distribution(rand, waves, args) -> pd.DataFrame:
    rows = []
    for w in waves:
        f = wave_sample(rand, w, args.age_min, args.age_max)
        grp = child_group(f["nkids"], args.top)
        domain = f["in_age"] & grp.notna() & (f["weight"] > 0)
        for g in sorted(grp[domain].unique()):
            est = weighted_proportion((grp == g).astype(float), f["weight"], domain,
                                      f["strata"], f["psu"])
            rows.append({"wave": w, "year": WAVE_YEARS[w],
                         "children": group_label(g, args.top),
                         "n_group": int((domain & (grp == g)).sum()),
                         "n_age_sample": est["n"], "share": est["share"], "se": est["se"]})
        missing = int((f["in_age"] & (f["weight"] > 0) & grp.isna()).sum())
        if missing:
            print(f"  wave {w}: {missing} age-eligible respondents missing child count (excluded)")
    return pd.DataFrame(rows)


def estimate_contact(rand, lb_files, crosswalk, args) -> tuple[pd.DataFrame, dict]:
    rows, used = [], {}
    for year, entry in lb_files.items():
        w = CORE_YEAR_TO_WAVE.get(year)
        if w is None or f"h{w}child" not in rand:
            print(f"  {year}: no matching RAND wave; skipped")
            continue
        lb, meta = read_lb(entry)
        items = crosswalk.get(year) or discover_items(meta)
        items.setdefault("weight", None)
        labels = dict(zip(meta["name"], meta["label"]))
        used[year] = {**items, "labels": {v: labels.get(v, "")
                                          for v in items["contact"] + list(items["positive"].values())
                                          + ([items["weight"]] if items["weight"] else [])}}
        if not items["contact"] or len(items["positive"]) < 2:
            print(f"  {year}: could not identify children contact/support items "
                  f"(found {items}); supply them via --crosswalk. Skipped.")
            continue

        lb["hhidpn"] = (pd.to_numeric(lb["HHID"], errors="coerce") * 1000
                        + pd.to_numeric(lb["PN"], errors="coerce"))
        meas = build_measures(lb, items, args.warm_threshold)
        meas["hhidpn"] = lb["hhidpn"]
        if items["weight"]:
            meas["lb_weight"] = pd.to_numeric(lb[items["weight"]], errors="coerce")
        meas = meas.drop_duplicates("hhidpn")

        f = wave_sample(rand, w, args.age_min, args.age_max).merge(meas, on="hhidpn", how="left")
        if items["weight"]:
            f["weight"] = f["lb_weight"].fillna(0)
        else:
            print(f"  {year}: no LBQ weight found; using core respondent weight "
                  f"(LBQ subsample/nonresponse not adjusted)")
            used[year]["weight_note"] = "core respondent weight (no LBQ weight found)"

        grp = child_group(f["nkids"], args.top)
        base = f["in_age"] & (f["weight"] > 0) & (grp >= 1)
        groups = [(group_label(g, args.top), grp == g) for g in sorted(grp[base].unique())]
        groups.append(("1+ (any)", grp >= 1))
        for label, gmask in groups:
            dom = base & gmask
            row = {"wave": w, "year": WAVE_YEARS[w], "children": label,
                   "n_lbq_respondents": int((dom & (f["weekly_contact"].notna()
                                                    | f["warm"].notna())).sum())}
            for oc in OUTCOMES:
                est = weighted_proportion(f[oc], f["weight"], dom, f["strata"], f["psu"])
                row[f"n_{oc}"] = est["n"]
                row[f"share_{oc}"] = est["share"]
                row[f"se_{oc}"] = est["se"]
            rows.append(row)
    return pd.DataFrame(rows), used


def pivot_md(df: pd.DataFrame, value: str, se: str | None, n: str) -> str:
    def cell(r):
        if pd.isna(r[value]):
            return "–"
        s = f"{100 * r[value]:.1f}"
        if se and not pd.isna(r[se]):
            s += f" ({100 * r[se]:.1f})"
        return s
    d = df.assign(cell=df.apply(cell, axis=1))
    order = list(dict.fromkeys(df["children"]))
    order = sorted([c for c in order if c[0].isdigit() and "(" not in c],
                   key=lambda c: int(c.rstrip("+"))) + [c for c in order if "(" in c]
    tab = d.pivot(index="year", columns="children", values="cell")[order]
    tab = tab.loc[sorted(tab.index, key=lambda y: int(y[:4]))]
    tab["N"] = df.groupby("year")[n].sum() if n == "n_group" else \
        df[df["children"] == "1+ (any)"].set_index("year")[n]
    tab = tab.fillna("–")
    header = ["Year"] + [str(c) for c in tab.columns]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in tab.iterrows()]
    return "\n".join(md)


def write_report(dist, contact, used, args, out: Path) -> None:
    lines = [
        f"# Living children and frequent warm contact, HRS respondents aged {args.age_min}-{args.age_max}",
        "",
        "Cells are weighted percentages with linearized standard errors in parentheses "
        "(HRS strata RAESTRAT / SECU RAEHSAMP).",
        "",
        "## 1. Distribution by number of living children",
        "",
        "Share of respondents aged "
        f"{args.age_min}-{args.age_max} with each number of living children (RAND `HwCHILD`). "
        "Rows sum to 100%. N = unweighted respondents.",
        "",
        pivot_md(dist, "share", "se", "n_group"),
        "",
    ]
    if not contact.empty:
        for oc, title in [("frequent_warm", "Frequent warm contact (weekly+ contact AND warm relationship)"),
                          ("weekly_contact", "Component: contact with children at least weekly (any mode)"),
                          ("warm", "Component: warm relationship (positive-support score)")]:
            lines += [f"## 2{'abc'[OUTCOMES.index(oc)]}. {title}", "",
                      "Within each number-of-children group (LBQ respondents with 1+ children). "
                      "N = unweighted LBQ respondents with a valid measure, all child groups.", "",
                      pivot_md(contact, f"share_{oc}", f"se_{oc}", f"n_{oc}"), ""]
    lines += [
        "## Definitions",
        "",
        f"* **Sample**: RAND HRS respondents interviewed in the wave, age at interview "
        f"(`RwAGEY_B`) {args.age_min}-{args.age_max}, positive respondent weight "
        "(`RwWTRESP`, or `RwWTR_NH` for nursing-home residents).",
        f"* **Living children**: RAND `HwCHILD` (living children of the respondent and spouse/partner, "
        f"including step- and adopted children); top-coded at {args.top}+.",
        "* **Weekly contact**: in the Leave-Behind Questionnaire (LBQ), contact with children "
        "'three or more times a week' or 'once or twice a week' via any mode "
        "(meet up, phone, write/e-mail, and newer modes where asked).",
        f"* **Warm**: mean of the LBQ positive-support items about children "
        f"(understand how you feel / can rely on / can open up; 4 = a lot ... 1 = not at all) "
        f">= {args.warm_threshold} ({'some' if args.warm_threshold == 3 else 'threshold'}), with at least 2 of 3 answered.",
        "* **Frequent warm contact** = weekly contact AND warm. LBQ weights are used where available.",
        "",
        "## Caveats",
        "",
        "* 1992-1995/96: the HRS (born 1931-41) and AHEAD (born 1923 or earlier) cohorts did not "
        "cover everyone aged 65-75, so those waves are not representative of the full 65-75 "
        "population (in 1992 most 65-75 respondents are age-ineligible spouses). From 1998 on, "
        "the steady-state design covers ages 51+.",
        "* Contact/warmth items exist only in the LBQ (2004 pilot; 2006-2022). Each wave the LBQ "
        "goes to a random half of the sample, so each person is observed every other wave.",
        "* 2020 interviews were largely by phone/web during COVID-19; contact patterns that year "
        "may reflect the pandemic.",
        "",
        "## LBQ variables used",
        "",
        "```json",
        json.dumps(used, indent=2, default=str),
        "```",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rand", required=True, type=Path, help="RAND HRS Longitudinal .dta file")
    ap.add_argument("--core-dir", type=Path, help="Directory containing HRS core H{yy}LB_R files")
    ap.add_argument("--crosswalk", type=Path, help="JSON overriding LBQ item names per year")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--age-min", type=int, default=65)
    ap.add_argument("--age-max", type=int, default=75)
    ap.add_argument("--top", type=int, default=6, help="Top-code for number of children (default 6+)")
    ap.add_argument("--warm-threshold", type=float, default=3.0,
                    help="Min mean positive-support score (4=a lot..1=not at all); default 3 = 'some'")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.rand} ...")
    rand = read_rand(args.rand, list(WAVE_YEARS))
    waves = [w for w in WAVE_YEARS if f"h{w}child" in rand and f"r{w}agey_b" in rand]
    print(f"RAND waves available: {', '.join(WAVE_YEARS[w] for w in waves)}")

    dist = estimate_children_distribution(rand, waves, args)
    dist.to_csv(args.out / "children_distribution.csv", index=False)

    contact, used = pd.DataFrame(), {}
    if args.core_dir:
        lb_files = find_lb_files(args.core_dir)
        print(f"LBQ files found for: {', '.join(map(str, lb_files)) or 'none'}")
        contact, used = estimate_contact(rand, lb_files, load_crosswalk(args.crosswalk), args)
        contact.to_csv(args.out / "contact_by_children.csv", index=False)
        (args.out / "lbq_crosswalk_used.json").write_text(json.dumps(used, indent=2, default=str))
    else:
        print("No --core-dir given: skipping contact estimates.")

    write_report(dist, contact, used, args, args.out)
    print(f"Wrote results to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
