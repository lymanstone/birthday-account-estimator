# HRS: living children and frequent warm contact, ages 65–75

This script uses Health and Retirement Study (HRS) microdata to estimate:

1. **The share of people aged 65–75 with each number of living children** (0, 1, …, 6+), for every
   RAND HRS wave: 1992, 1993/94, 1995/96, 1998, then every two years through 2022.
2. **Within each number-of-children group, the share reporting frequent warm contact** with their
   children. This uses the Leave-Behind Psychosocial Questionnaire (LBQ), so it covers 2004 (pilot) and
   2006–2022.

The repository contains no HRS data. HRS data cannot be redistributed under its conditions of use.

## Data you need (free, registration required at hrsdata.isr.umich.edu)

| File | Used for |
|---|---|
| RAND HRS Longitudinal File 2022 (V1), Stata: `randhrs1992_2022v1.dta` | age, weights, number of living children, design variables |
| HRS Core files 2004–2022, Leave-Behind respondent section `H{yy}LB_R` (`.da` data + `.dct` Stata dictionary, or a converted `.dta`) | children contact and support items, LBQ weights |

Put the core files anywhere under one directory. The script searches it recursively for `H06LB_R.da`,
`H08LB_R.da`, and so on.

## Run

```bash
pip install pandas numpy
python -m hrs_children_contact.analysis \
    --rand /data/randhrs1992_2022v1.dta \
    --core-dir /data/hrs_core \
    --out results/
```

The outputs go to `results/`: `children_distribution.csv`, `contact_by_children.csv`,
`lbq_crosswalk_used.json` and `report.md`, which has formatted tables, definitions and caveats.

Options: `--age-min/--age-max` (default 65/75), `--top` (top-code for number of children, default 6),
`--warm-threshold` (default 3.0 = "some" support on average; use 4.0 for "a lot"), and `--crosswalk`.

### Check the LBQ crosswalk

LBQ variable names change every wave, so the script finds the children items from their **variable
labels**:

- contact items: meet up, phone, write/e-mail, plus social media or video where asked
- positive-support items: understand / rely on / open up
- the LBQ weight

Compare `lbq_crosswalk_used.json` with the HRS codebook for each year. If anything is wrong or missing,
pass a JSON override:

```json
{"2006": {"contact": ["KLB...A", "KLB...B", "KLB...C"],
          "positive": {"understand": "KLB...", "rely": "KLB...", "open_up": "KLB..."},
          "weight": "KLBWGTR"}}
```

The script assumes the standard LBQ codings:

- contact frequency: 1 = 3+ times a week … 6 = less than once a year or never
- support: 1 = a lot … 4 = not at all

Values outside these ranges (DK/RF) are treated as missing.

## Definitions

- **Sample:** respondents interviewed in the wave whose age at interview is 65–75 (`RwAGEY_B`), with a
  positive respondent weight (`RwWTRESP`, or `RwWTR_NH` in nursing homes).
- **Living children:** RAND `HwCHILD`, which counts the respondent's and spouse's children, including
  step- and adopted children.
- **Frequent contact:** contact with children at least once a week by any mode.
- **Warm:** the mean of the three positive-support items (recoded 4 = a lot … 1 = not at all) is at least
  the threshold, with at least 2 of the 3 items answered.
- **Frequent warm contact:** frequent contact **and** warm. The two components are reported separately as
  well.
- **Estimation:** weighted shares, using LBQ weights for the contact measures. Standard errors are
  Taylor-linearized with `RAESTRAT` / `RAEHSAMP` and correct subpopulation (domain) variance.

## Caveats

- In 1992–1995/96 the HRS and AHEAD cohorts did not cover all 65–75 year-olds. Those waves are not
  representative of that age group. From 1998 on, the sample covers ages 51 and older.
- HRS does not ask directly about "warm" contact. The definition above (weekly contact plus positive
  support) is one reasonable operationalization. The components are reported so you can use others.

## Tests

The tests run on synthetic data and check the mechanics only:

```bash
python -m unittest discover -s hrs_children_contact/tests -t .
```
