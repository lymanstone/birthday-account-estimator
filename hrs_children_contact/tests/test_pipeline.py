"""Mechanics tests on SYNTHETIC data (no real HRS data is used or shipped).

Run: python -m unittest discover -s hrs_children_contact/tests -t .
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hrs_children_contact import analysis
from hrs_children_contact.hrsio import parse_dct
from hrs_children_contact.lbq import build_measures, discover_items
from hrs_children_contact.survey import weighted_proportion


class SurveyTests(unittest.TestCase):
    def test_point_estimate_and_se(self):
        y = pd.Series([1, 0, 1, 1, 0, 0, 1, 0], dtype=float)
        w = pd.Series([1, 2, 1, 2, 1, 2, 1, 2], dtype=float)
        h = pd.Series([1, 1, 1, 1, 2, 2, 2, 2])
        c = pd.Series([1, 1, 2, 2, 1, 1, 2, 2])
        dom = pd.Series([True] * 8)
        est = weighted_proportion(y, w, dom, h, c)
        p = (w * y).sum() / w.sum()
        self.assertAlmostEqual(est["share"], p)
        # Hand-computed linearized variance.
        z = w * (y - p) / w.sum()
        var = 0.0
        for hh in (1, 2):
            t = z[h == hh].groupby(c[h == hh]).sum()
            var += 2 / 1 * ((t - t.mean()) ** 2).sum()
        self.assertAlmostEqual(est["se"], np.sqrt(var))

    def test_domain_excludes_others(self):
        y = pd.Series([1.0, 0.0, 1.0, np.nan])
        w = pd.Series([1.0, 1.0, 5.0, 1.0])
        dom = pd.Series([True, True, False, True])
        est = weighted_proportion(y, w, dom)
        self.assertEqual(est["n"], 2)
        self.assertAlmostEqual(est["share"], 0.5)


class LbqTests(unittest.TestCase):
    META = pd.DataFrame({
        "name": ["KLB001", "KLB010A", "KLB010B", "KLB010C", "KLB011A", "KLB011B", "KLB011C",
                 "KLB011D", "KLB020A", "KLBWGTR"],
        "label": ["DO YOU HAVE ANY CHILDREN", "CHILDREN - HOW OFTEN MEET UP",
                  "CHILDREN - HOW OFTEN SPEAK ON PHONE", "CHILDREN - HOW OFTEN WRITE OR EMAIL",
                  "CHILDREN - UNDERSTAND THE WAY YOU FEEL", "CHILDREN - RELY ON THEM",
                  "CHILDREN - OPEN UP TO THEM", "CHILDREN - CRITICIZE YOU",
                  "FRIENDS - HOW OFTEN MEET UP", "LEAVE BEHIND WEIGHT"],
    })

    def test_discovery(self):
        items = discover_items(self.META)
        self.assertEqual(items["contact"], ["KLB010A", "KLB010B", "KLB010C"])
        self.assertEqual(items["positive"], {"understand": "KLB011A", "rely": "KLB011B",
                                             "open_up": "KLB011C"})
        self.assertEqual(items["weight"], "KLBWGTR")

    def test_measures(self):
        items = discover_items(self.META)
        df = pd.DataFrame({
            #           weekly+warm  monthly+warm  weekly+cold  missing all  weekly, DK support
            "KLB010A": [1,           3,            2,           np.nan,      6],
            "KLB010B": [np.nan,      4,            5,           np.nan,      1],
            "KLB010C": [6,           6,            6,           np.nan,      6],
            "KLB011A": [1,           2,            4,           np.nan,      8],
            "KLB011B": [2,           2,            3,           np.nan,      9],
            "KLB011C": [np.nan,      1,            4,           np.nan,      np.nan],
        })
        m = build_measures(df, items, warm_threshold=3.0)
        self.assertEqual(m["weekly_contact"].tolist()[:3], [1, 0, 1])
        self.assertTrue(np.isnan(m["weekly_contact"][3]))
        self.assertEqual(m["warm"].tolist()[:3], [1, 1, 0])
        self.assertTrue(np.isnan(m["warm"][4]))
        self.assertEqual(m["frequent_warm"].tolist()[:3], [1, 0, 0])
        self.assertTrue(np.isnan(m["frequent_warm"][3]))
        self.assertTrue(np.isnan(m["frequent_warm"][4]))


class EndToEndTest(unittest.TestCase):
    def test_full_run(self):
        rng = np.random.default_rng(0)
        n = 4000
        rand = pd.DataFrame({
            "hhidpn": np.arange(n) * 1000 + 10 + 10_000_000,
            "raestrat": rng.integers(1, 20, n),
            "raehsamp": rng.integers(1, 3, n),
        })
        rand["hhid"] = (rand["hhidpn"] // 1000).astype(str).str.zfill(6)
        rand["pn"] = (rand["hhidpn"] % 1000).astype(str).str.zfill(3)
        for w in range(1, 17):
            rand[f"inw{w}"] = 1
            rand[f"r{w}agey_b"] = rng.integers(55, 85, n).astype(float)
            rand[f"r{w}wtresp"] = rng.uniform(500, 5000, n)
            rand[f"h{w}child"] = rng.poisson(2.5, n).astype(float)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rand.to_stata(tmp / "rand.dta", write_index=False)

            # Synthetic 2016 (wave 13) LB file in HRS fixed-width .da + .dct form.
            lb = rand[["hhid", "pn"]].sample(n // 2, random_state=1).reset_index(drop=True)
            k = len(lb)
            cols = {"PLB010A": rng.integers(1, 7, k), "PLB010B": rng.integers(1, 7, k),
                    "PLB011A": rng.integers(1, 5, k), "PLB011B": rng.integers(1, 5, k),
                    "PLB011C": rng.integers(1, 5, k)}
            wts = rng.integers(1000, 9999, k)
            lines = [f"{h}{p}" + "".join(str(cols[c][i]) for c in cols) + f"{wts[i]:6d}"
                     for i, (h, p) in enumerate(zip(lb["hhid"], lb["pn"]))]
            core = tmp / "core" / "h16"
            core.mkdir(parents=True)
            (core / "H16LB_R.da").write_text("\n".join(lines) + "\n")
            labels = {"PLB010A": "CHILDREN HOW OFTEN MEET UP", "PLB010B": "CHILDREN HOW OFTEN PHONE",
                      "PLB011A": "CHILDREN UNDERSTAND FEEL", "PLB011B": "CHILDREN RELY ON THEM",
                      "PLB011C": "CHILDREN OPEN UP"}
            dct = ['infile dictionary {', '  _column(1)   str6   HHID   %6s  "HOUSEHOLD ID"',
                   '  _column(7)   str3   PN     %3s  "PERSON NUMBER"']
            for i, c in enumerate(cols):
                dct.append(f'  _column({10 + i})  byte   {c}  %1f  "{labels[c]}"')
            dct.append('  _column(15)  long   PLBWGTR  %6f  "LEAVE BEHIND WEIGHT"')
            dct.append("}")
            (core / "H16LB_R.dct").write_text("\n".join(dct) + "\n")
            self.assertEqual(len(parse_dct(core / "H16LB_R.dct")), 8)

            out = tmp / "out"
            analysis.main(["--rand", str(tmp / "rand.dta"), "--core-dir", str(tmp / "core"),
                           "--out", str(out)])

            dist = pd.read_csv(out / "children_distribution.csv")
            self.assertEqual(dist["wave"].nunique(), 16)
            sums = dist.groupby("wave")["share"].sum()
            np.testing.assert_allclose(sums, 1.0)
            # Synthetic weights are independent of children -> near Poisson(2.5) shares.
            w8 = dist[dist["wave"] == 8].set_index("children")["share"]
            self.assertAlmostEqual(w8["0"], np.exp(-2.5), delta=0.03)

            contact = pd.read_csv(out / "contact_by_children.csv", dtype={"children": str})
            self.assertEqual(set(contact["year"]), {2016})
            anyk = contact[contact["children"] == "1+ (any)"].iloc[0]
            # Random uniform codes: P(weekly) = 1 - (4/6)^2; frequent_warm < weekly.
            self.assertAlmostEqual(anyk["share_weekly_contact"], 1 - (4 / 6) ** 2, delta=0.05)
            self.assertLess(anyk["share_frequent_warm"], anyk["share_weekly_contact"])
            self.assertTrue((contact["se_frequent_warm"] > 0).all())
            used = json.loads((out / "lbq_crosswalk_used.json").read_text())
            self.assertEqual(used["2016"]["weight"], "PLBWGTR")
            self.assertIn("Frequent warm contact", (out / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
