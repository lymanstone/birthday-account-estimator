"""Design-based weighted proportions for HRS complex-sample data.

Point estimates are weighted ratio means. Standard errors use Taylor
linearization with the HRS sampling error stratum (RAESTRAT) and
sampling error computation unit (RAEHSAMP), treating SECUs as
with-replacement PSUs -- the approach recommended in the HRS
"Sampling Weights" documentation and equivalent to Stata's
`svyset raehsamp [pw=w], strata(raestrat)` with `subpop()` estimation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def weighted_proportion(
    y: pd.Series,
    w: pd.Series,
    domain: pd.Series,
    strata: pd.Series | None = None,
    psu: pd.Series | None = None,
) -> dict:
    """Weighted share of y==1 within `domain`, with linearized SE.

    All arguments are aligned Series over the *full* wave sample, so that
    domain (subpopulation) variance is computed correctly: observations
    outside the domain contribute zero scores but still count toward the
    stratum/PSU structure.

    y: 0/1 (NaN allowed; NaN rows are dropped from the domain).
    """
    y = pd.to_numeric(y, errors="coerce")
    w = pd.to_numeric(w, errors="coerce").fillna(0.0)
    d = domain.fillna(False).astype(bool) & y.notna() & (w > 0)

    n = int(d.sum())
    if n == 0:
        return {"n": 0, "share": np.nan, "se": np.nan}

    wd = w.where(d, 0.0)
    yd = y.where(d, 0.0)
    total_w = wd.sum()
    p = float((wd * yd).sum() / total_w)

    se = np.nan
    if strata is not None and psu is not None:
        # Linearized score for a ratio estimator.
        z = wd * (yd - p) / total_w
        frame = pd.DataFrame({"z": z, "h": strata, "c": psu})
        frame = frame[frame["h"].notna() & frame["c"].notna()]
        psu_tot = frame.groupby(["h", "c"], observed=True)["z"].sum().reset_index()
        var = 0.0
        for _, g in psu_tot.groupby("h"):
            n_h = len(g)
            if n_h < 2:
                continue  # singleton stratum contributes nothing (certainty)
            dev = g["z"] - g["z"].mean()
            var += n_h / (n_h - 1) * float((dev**2).sum())
        se = float(np.sqrt(var))

    return {"n": n, "share": p, "se": se}
