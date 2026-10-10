"""Children contact & relationship-quality items from the HRS Leave-Behind
Psychosocial and Lifestyle Questionnaire (LBQ, 2004/2006-2022).

The LBQ asks, about the respondent's children as a group:
  * contact frequency by mode: meet up (in person), speak on the phone,
    write or e-mail (and in later waves, social media / video chat), coded
      1 = three or more times a week   2 = once or twice a week
      3 = once or twice a month        4 = every few months
      5 = once or twice a year         6 = less than once a year or never
  * positive support: "How much do they really understand the way you feel
    about things?", "...rely on them if you have a serious problem?",
    "...open up to them if you need to talk about your worries?", coded
      1 = a lot   2 = some   3 = a little   4 = not at all

Variable names change every wave (e.g. KLB..., LLB..., MLB...), so items
are located from their variable labels. Always review the printed
crosswalk against the HRS codebook; use --crosswalk to override.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CHILD_RE = re.compile(r"\b(?:CHILD|CHILDREN|KIDS?)\b", re.IGNORECASE)
CONTACT_RE = re.compile(r"MEET|PHONE|WRITE|E-?MAIL|SOCIAL MEDIA|SKYPE|FACEBOOK|VIDEO|TEXT",
                        re.IGNORECASE)
POSITIVE_RE = {
    "understand": re.compile(r"UNDERSTAND", re.IGNORECASE),
    "rely": re.compile(r"RELY", re.IGNORECASE),
    "open_up": re.compile(r"OPEN\s*UP", re.IGNORECASE),
}
EXCLUDE_RE = re.compile(r"GRAND|HOW MANY|ANY CHILD|NUMBER OF", re.IGNORECASE)

WEEKLY_CODES = {1, 2}  # three+ times a week, once or twice a week


def discover_items(meta: pd.DataFrame) -> dict:
    """Map LBQ children items to roles using variable labels."""
    child = meta[meta["label"].str.contains(CHILD_RE)
                 & ~meta["label"].str.contains(EXCLUDE_RE)]
    contact = child[child["label"].str.contains(CONTACT_RE)]["name"].tolist()
    positive = {}
    for role, rx in POSITIVE_RE.items():
        hits = child[child["label"].str.contains(rx)]["name"].tolist()
        if hits:
            positive[role] = hits[0]
    weight = meta[meta["name"].str.fullmatch(r"[A-Z]LBWGTR")
                  | meta["label"].str.contains(r"LEAVE.?BEHIND.*WEIGHT|LB.*WEIGHT",
                                               case=False, regex=True)]["name"].tolist()
    return {"contact": contact, "positive": positive,
            "weight": weight[0] if weight else None}


def load_crosswalk(path: Path | None) -> dict:
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text())
    return {int(k): v for k, v in raw.items()}


def _clean(s: pd.Series, lo: int, hi: int) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s.between(lo, hi))


def build_measures(df: pd.DataFrame, items: dict, warm_threshold: float) -> pd.DataFrame:
    """Return weekly_contact, warm, frequent_warm (0/1/NaN) per respondent.

    weekly_contact: contact at least once a week by any mode (missing only if
                    every mode is missing).
    warm:           mean positive-support score (recoded 4=a lot .. 1=not at
                    all) >= warm_threshold, requiring at least 2 of 3 items.
    frequent_warm:  weekly_contact AND warm (0 when either is known to be 0).
    """
    out = pd.DataFrame(index=df.index)

    modes = pd.DataFrame({c: _clean(df[c], 1, 6) for c in items["contact"] if c in df})
    if modes.empty:
        out["weekly_contact"] = np.nan
    else:
        any_obs = modes.notna().any(axis=1)
        weekly = modes.isin(WEEKLY_CODES).any(axis=1).astype(float)
        out["weekly_contact"] = weekly.where(any_obs)

    pos = pd.DataFrame({r: 5 - _clean(df[c], 1, 4)
                        for r, c in items["positive"].items() if c in df})
    if pos.empty:
        out["warm"] = np.nan
    else:
        min_items = min(2, pos.shape[1])
        score = pos.mean(axis=1).where(pos.notna().sum(axis=1) >= min_items)
        out["warm"] = (score >= warm_threshold).astype(float).where(score.notna())

    # 0 if either component is known to be 0, 1 if both are 1, else missing.
    wk, wm = out["weekly_contact"], out["warm"]
    out["frequent_warm"] = np.where((wk == 1) & (wm == 1), 1.0,
                                    np.where((wk == 0) | (wm == 0), 0.0, np.nan))
    return out
