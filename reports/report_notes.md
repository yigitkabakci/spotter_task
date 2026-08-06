# Report Notes

Findings that must reach the written report (Milestone 9). Collected as they emerge so the
report is assembled from evidence rather than reconstructed from memory at the end.

Last updated: end of EDA Group D (Milestone 2).

---

## Planned report structure

1. Problem framing and what the model is for
2. Data quality findings
3. Split and validation strategy *(required deliverable)*
4. Feature engineering decisions
5. Model comparison and results
6. **Structural error floor** *(section requested explicitly — see N7)*
7. The December scenario and its constraints
8. December chart from `score.py` *(required deliverable)*
9. Limitations and what I would do with more time

---

## N1 — The split has to be time-based, and the data says so

`validation.csv` covers 2025-11-01 → 2025-12-31, strictly after the training window, with zero
overlapping days. A random k-fold would let the model learn from the future and would not
resemble deployment at all. Candidate cutoff: **2025-09-01** — the most recent data, and a
two-month hold-out matching the two-month prediction horizon.

Worth stating carefully in the report: September and October also carry a market regime close to
the validation window (`market_index` 0.89 and 0.96 vs. 0.92 and 0.93). That is presented as a
*confirmation*, not as the reason for the choice. Choosing a cutoff because it reproduces the
validation set's feature distribution would be validation leakage, and saying so demonstrates the
distinction is understood.

## N2 — The target is multiplicative, and that is why the model fits the log

Not "the target was skewed so I took logs". The evidence is that the coefficient of variation is
flat at 0.21–0.29 across every distance bucket above 250 miles while absolute residuals fan out
with distance. Constant *relative* error is the condition under which log-space is correct.
Supporting numbers: skew 1.90 → -0.49, log-log correlation with distance 0.967 vs. 0.909 raw.

## N3 — Pricing follows a power law, not a straight line

`rate ≈ 5.21 × distance^0.871`. The exponent below 1 is economies of scale, visible directly in
rate-per-mile: \$2.75/mi under 250 miles falling to \$1.87/mi beyond 2,500. A linear fit implies a
\$268 base charge at zero miles, a plausible stand-in for minimum/accessorial charges. Good chart
for the report.

## N4 — `weight` carries a recoverable sign corruption

292 rows (0.61%) are negative. Their `|weight|` distribution is indistinguishable from the
positive rows on every statistic, the corruption is not clustered on pickup (p=0.84), delivery
(p=0.75), equipment or month after multiple-comparison correction, and it is not a corrupted batch
(uniform along `load_id`, KS p=0.056; 2 adjacent pairs vs. ~1.8 expected). Repair with `abs()`,
keep the rows, retain the sign as a feature. The point for the report: 0.6% of rows were recovered
instead of discarded, and the decision was justified rather than assumed.

## N5 — Two data "problems" were false alarms

Worth including, because ruling things out is part of the work:

- 2,345 rows exceed the 45,000 lb legal payload — but `weight` is clipped to `[5,000, 47,500]` by
  the generator, with 1,191 rows sitting exactly on the cap. An artifact, not an error.
- Circuity reaches 9.6 — but the extremes are all short lanes where `distance` is floored at 70
  miles and the approximate coordinates put the cities a few miles apart. Median circuity is 1.18,
  exactly what real road networks produce.

## N6 — Coordinates are not accurate enough for derived geometry

Philadelphia sits at longitude -72.97 against a true -75.16. Combined with the 70-mile distance
floor, any great-circle, bearing or detour feature would encode noise precisely on the short-haul
lanes where rate-per-mile is most volatile. `distance` is the trustworthy geography column.

## N7 — Structural error floor *(requested as its own section)*

**Claim for the report:** a specific portion of the final MAE is structurally irreducible, because
the data contains strong evidence of symmetric injected noise.

Supporting evidence:

- Measured against what each load's own distance predicts, `rate_ratio` sits in a tight band —
  1st percentile 0.84, 99th percentile 1.21.
- Beyond that there is a genuine discontinuity: **zero loads fall between 1.5× and 2.0×** of their
  distance-implied rate, or between 0.5× and 0.67×. This is a separate population, not a tail.
- 676 loads (1.41%), near-symmetric: 340 high, 336 low.
- Even across months (1.26%–1.65%) and equipment types (1.35%–1.51%) — random corruption, not a
  real pricing phenomenon tied to any segment.
- Symmetric multiplicative corruption carries no signal, so no model can learn it.
- `validation.csv` has no reason to be free of the same ~1.4%, and without labels the affected
  rows cannot be identified.

Consequence to state plainly: the reported metric should be read with this floor in mind, not as a
modelling failure. If time allows, quantify the floor by simulating the same contamination on
hold-out predictions and reporting the MAE it alone produces.

## N8 — 12% of the prediction set is a cold-start problem

Eight cities — Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego —
appear only in `validation.csv`, entering on 2025-11-01 and persisting to the end. They touch
1,447 rows, **12.06% of the submission**. On missing rates, negative-weight rate, median distance,
mean `market_index` and mean `quote_signal` those rows match the rest of validation exactly, so
this is a deliberate cold-start test rather than corruption. An encoding that breaks on unseen
categories breaks on one row in eight.

## N9 — Three anomaly populations, three separate causes

Checked explicitly rather than assumed. Sign-corrupted weight and rate anomalies share 9 rows
against 4.1 expected (Fisher p = 0.024) — nominally significant but resting on nine rows, with
uncorrelated monthly incidence (r = -0.023) and a lane overlap of 62 that sits inside the
permutation null of 55.5 ± 6.3 (p = 0.171). Reported as *not established*, not *ruled out*. The
unseen cities are a different phenomenon entirely.

## N10 — The December scenario is feature-constrained by design

`december-chart-inputs.csv` supplies six inputs; seven columns from the training schema are
absent, including `market_index` and `quote_signal`. `score.py` enforces the column list, so the
file cannot be extended. This is a modelling constraint, not an inference detail — if the main
model leans on those features, a second model restricted to the December-available subset is
required, and that has to be decided before training rather than after.

## N11 — The multiplicative structure is confirmed three independent ways

This is the strongest modelling argument in the report, and it should not be presented as "the
target was skewed so I took logs":

1. Coefficient of variation flat at 0.21–0.29 across every distance bucket above 250 miles, while
   absolute residuals fan out with distance.
2. The equipment premium is constant across haul length — Reefer 12.73%–13.13%, Flatbed
   8.06%–8.78% from the shortest bucket to the longest.
3. The weight curves for the three equipment types are parallel: +7.6% (Dry Van), +7.8% (Flatbed),
   +7.3% (Reefer) from the lightest decile to the heaviest.

Three separate effects that all compose as multipliers. That is a structural claim about how
pricing works, and it is what justifies the log target.

## N12 — Measuring against the wrong target hides real features

Good methodological point for the report. `quote_signal` and `market_index` both look useless
against `posted_rate` because distance dominates it (mutual information 2.15, against 0.005 for
equipment). Measured against the **distance-adjusted** target the ordering inverts completely:

| feature | MI vs log(rate) | MI vs log(rate_ratio) |
|---|---|---|
| `equipment` | 0.005 | **0.363** |
| `quote_signal` | 0.182 | **0.107** |
| `weight` | 0.006 | 0.075 |
| `market_index` | 0.001 | 0.063 |
| `distance` | 2.148 | 0.014 |

`distance` correctly collapsing to ~0 confirms the adjustment is doing what it claims. The
practical consequence: `quote_signal` was nearly written off as a red herring on the strength of a
weak linear correlation, and it is in fact the second most informative feature available.

## N13 — Equipment and weight are clean, stable, independent effects

Flatbed prices +8.3% and Reefer +13.0% over Dry Van on a distance-adjusted basis, and the mix does
not drift between training and validation (chi2 = 0.60, p = 0.739). Weight lifts the
distance-adjusted rate +7.6% from the lightest decile to the heaviest, saturating above ~40,000 lb,
and is uncorrelated with distance (Spearman 0.004) so it is independent information rather than a
proxy for haul length.

## N14 — `quote_signal` has three regimes, and the prediction window is the empty one

The centrepiece finding. Worth a full section with the table.

Measured as `posted_rate ÷ (quote_signal × distance)`, the share of loads reproducing the rate
within ±2% is 92–94% in January, February, March, June and September, and 6.7–7.1% in April, May,
July and October. The switches land exactly on month boundaries and are not a property of the
individual load — within August the exact share is flat across equipment (8.8–10.4%), weight
deciles (8.9–12.3%) and day of week (8.7–11.8%).

A fingerprint test then showed there are three regimes, not two. In a mirror month `quote_signal`
*is* the realised rate per mile, so it inherits every structure the rate has; in four other months
it inherits the exact mirror image:

| regime | months | Reefer/Dry Van | Flatbed/Dry Van | ρ vs. weight | ρ vs. distance |
|---|---|---|---|---|---|
| Mirror | Jan, Feb, Mar, Jun, Sep | 1.12–1.15 | 1.07–1.11 | +0.19 to +0.21 | -0.76 to -0.79 |
| Inverted | Apr, May, Jul, Oct | 0.87–0.89 | 0.91–0.93 | -0.20 to -0.24 | +0.77 to +0.79 |
| Null | Aug, **Nov, Dec** | 1.00 | 0.99–1.00 | ~0.01 | ~0.01–0.02 |
| *realised rate/mile* | *reference* | *1.1297* | *1.0848* | *+0.199* | *-0.7357* |

**The fingerprint needs no target**, so it runs on `validation.csv` — and November and December
are both null-regime. In the period being scored, the feature is verifiably noise, established
without touching a label.

**On the ±2% figure — worth pre-empting the obvious challenge.** That cut-off was chosen by eye,
and at row level the deviation distribution is a smooth continuum with no gap, so any single
row-level threshold is arbitrary. The classification does not rest on it. Two threshold-free facts
carry it instead: (1) the *daily* exact-share is strictly bimodal — clusters at [0.027, 0.143] and
[0.873, 0.993] with **zero days** between 0.20 and 0.80; (2) the fingerprint statistics form three
tight non-overlapping clusters, with `ρ(quote_signal, distance)` spanning -0.788 to -0.758,
+0.773 to +0.789, and +0.011 to +0.018, roughly 0.75 apart. The monthly separation also survives
every threshold tested from ±0.5% to ±10%. Quote the "92–94%" figure with its ±2% qualifier
attached; the three-regime structure needs no qualifier.

Rejection is therefore not "it did not help". Nine of ten training months contain a strong
relationship, four of them pointing the wrong way, that does not exist in the two months being
predicted. This also resolves an apparent contradiction worth including: mutual information rated
the feature highly (0.107) while the linear decomposition gained +0.0004, because MI is blind to
sign and a single coefficient averages +0.78 and -0.78 to nothing.

## N15 — `market_index` is real, and recoverable for December

It behaves as a market index should: 97.8% of its variance is between days, the rate responds
contemporaneously (lead/lag correlation peaks at lag 0, r = 0.688), and the response is monotone
and multiplicative — +6.4% lift from the lowest decile to the highest. It adds 8.6 points of
explained variance to the decomposition, the largest contribution after equipment and weight.

The R1 resolution is worth stating plainly, because it reverses an assumption carried through most
of the EDA: `december-chart-inputs.csv` lacks the column, but `validation.csv` covers the same
December and has it. All 31 dates are present with at least 159 non-null values each, and since the
index is a daily quantity the daily mean has a standard error of 0.00177 against a between-day
spread of 0.0713. The value is looked up by date rather than invented, and no second model is
needed. Present this as a deliberate judgement call — provided data used at its natural
granularity, not a statistic fitted on validation.

## N16 — Descriptive decomposition of the distance-adjusted target

Useful table for the feature-engineering section:

| features | R² on `log(rate_ratio)` | gain |
|---|---|---|
| equipment | 0.5226 | — |
| + weight | 0.6224 | +0.0998 |
| + `market_index` | 0.7081 | +0.0857 |
| + `quote_signal` instead | 0.6228 | +0.0004 |
| all four | 0.7099 | +0.0018 |

29% of the distance-adjusted variation remains unexplained, against a floor set by the 1.41%
contamination plus whatever genuine pricing noise exists — day-of-week, seasonality and lane
effects are still to be accounted for.

---

## Deliverable checklist

- [ ] `validation_predictions.csv` — `load_id,predicted_rate`, 12,000 rows, all positive
- [ ] Completed December CSV — original seven columns, in order, one row per December day
- [ ] December chart rendered via `score.py`
- [ ] Report PDF/DOCX covering split strategy + the chart
- [ ] Repository with run instructions
