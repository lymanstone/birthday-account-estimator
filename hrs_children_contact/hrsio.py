"""Readers for HRS public-release files.

* RAND HRS Longitudinal File (Stata .dta, e.g. randhrs1992_2022v1.dta)
* HRS Core Leave-Behind (LB) section files, either as the distributed
  fixed-width .da + Stata .dct dictionary pair, or as a converted .dta.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# RAND wave -> survey year label. Waves 2 and 3 combine AHEAD (1993, 1995)
# with HRS (1994, 1996) interviews.
WAVE_YEARS = {
    1: "1992", 2: "1993/94", 3: "1995/96", 4: "1998", 5: "2000", 6: "2002",
    7: "2004", 8: "2006", 9: "2008", 10: "2010", 11: "2012", 12: "2014",
    13: "2016", 14: "2018", 15: "2020", 16: "2022",
}
# HRS core two-digit file year -> RAND wave.
CORE_YEAR_TO_WAVE = {2004: 7, 2006: 8, 2008: 9, 2010: 10, 2012: 11, 2014: 12,
                     2016: 13, 2018: 14, 2020: 15, 2022: 16}

_DCT_LINE = re.compile(
    r"_column\(\s*(\d+)\s*\)\s+(\S+)\s+(\w+)\s+%(\d+)(?:\.\d+)?[a-z]+\s*(?:\"(.*)\")?",
    re.IGNORECASE,
)


def parse_dct(path: Path) -> pd.DataFrame:
    """Parse a Stata infile dictionary into (name, start, width, type, label)."""
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        m = _DCT_LINE.search(line)
        if m:
            start, vtype, name, width, label = m.groups()
            rows.append({"name": name.upper(), "start": int(start), "width": int(width),
                         "type": vtype.lower(), "label": (label or "").strip()})
    if not rows:
        raise ValueError(f"No variables found in dictionary {path}")
    return pd.DataFrame(rows)


def read_da(da_path: Path, dct: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    spec = dct if columns is None else dct[dct["name"].isin([c.upper() for c in columns])]
    colspecs = [(s - 1, s - 1 + w) for s, w in zip(spec["start"], spec["width"])]
    str_cols = {n: str for n, t in zip(spec["name"], spec["type"]) if t.startswith("str")}
    df = pd.read_fwf(da_path, colspecs=colspecs, names=list(spec["name"]),
                     dtype=str_cols, header=None)
    for col in df.columns:
        if col not in str_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_rand(path: Path, waves: list[int]) -> pd.DataFrame:
    """Load only the RAND variables this analysis needs, for the given waves."""
    with pd.read_stata(path, iterator=True, convert_categoricals=False) as reader:
        available = {c.lower(): c for c in reader.variable_labels()}

    wanted = ["hhidpn", "hhid", "pn", "raestrat", "raehsamp"]
    for w in waves:
        wanted += [f"inw{w}", f"r{w}agey_b", f"r{w}wtresp", f"r{w}wtr_nh", f"h{w}child"]
    cols = [available[c] for c in wanted if c in available]
    missing_core = [c for c in ["hhidpn", "raestrat", "raehsamp"] if c not in available]
    if missing_core:
        raise KeyError(f"RAND file is missing required variables: {missing_core}")

    df = pd.read_stata(path, columns=cols, convert_categoricals=False,
                       convert_missing=False)
    df.columns = [c.lower() for c in df.columns]
    return df


def find_lb_files(core_dir: Path) -> dict[int, dict]:
    """Locate Leave-Behind respondent files (H{yy}LB_R) under core_dir.

    Returns {year: {"data": path, "dct": path|None, "kind": "da"|"dta"}}.
    """
    found: dict[int, dict] = {}
    for p in Path(core_dir).rglob("*"):
        m = re.fullmatch(r"h(\d{2})lb_r\.(da|dta)", p.name.lower())
        if not m:
            continue
        year = 2000 + int(m.group(1))
        entry = found.setdefault(year, {})
        if m.group(2) == "dta":
            entry.update(data=p, kind="dta", dct=None)
        elif entry.get("kind") != "dta":
            dct = next((q for q in Path(core_dir).rglob("*")
                        if q.name.lower() == f"h{m.group(1)}lb_r.dct"), None)
            entry.update(data=p, kind="da", dct=dct)
    return dict(sorted(found.items()))


def read_lb(entry: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (data, variable metadata with name/label) for one LB file."""
    if entry["kind"] == "dta":
        with pd.read_stata(entry["data"], iterator=True) as reader:
            labels = reader.variable_labels()
        df = pd.read_stata(entry["data"], convert_categoricals=False)
        df.columns = [c.upper() for c in df.columns]
        meta = pd.DataFrame({"name": [k.upper() for k in labels],
                             "label": [str(v) for v in labels.values()]})
        return df, meta
    if entry.get("dct") is None:
        raise FileNotFoundError(f"No .dct dictionary found for {entry['data']}")
    meta = parse_dct(entry["dct"])
    return read_da(entry["data"], meta), meta[["name", "label"]]
