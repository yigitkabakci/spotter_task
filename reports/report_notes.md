# Report Notes

Findings that must reach the written report (Milestone 9). Collected as they emerge so the
report is assembled from evidence rather than reconstructed from memory at the end.

**EDA findings frozen at the end of Milestone 2.** Notes from Milestones 3–5 are appended as they
arise; the N1–N21 findings below are settled unless a model result contradicts one.

---

## How every claim in the report must be labelled

Four categories. Each finding carries one, next to the finding itself rather than in a section at
the end, so the distinction cannot quietly disappear during assembly.

| label | what it covers | epistemic weight |
|---|---|---|
| **Pre-specified** | Decisions made against criteria fixed before the result existed: the Milestone 3 split, the Milestone 4 pipeline, and experiments E0, E1/E2, E5/E6, E7a/E7b, E8 | Strongest. The criteria could not have been chosen to fit the answer |
| **Protocol amendment** | A1 and A2 only, each with its trigger stated. There is no A3 — one was proposed after E7a and withdrawn before being written | Weaker than pre-specified. Documented deviation, not a silent change |
| **Exploratory / descriptive** | All of Milestone 6, the E9 measurement, and the EDA itself | Describes; does not decide. No thresholds, so no false-positive decisions |
| **Limitation** | The seven items below | Stated, not solved |

## Limitations — must appear in the final report

These came out of the Milestone 5 protocol audit. They are recorded here so they are carried into
the report rather than quietly fixed, worked around, or forgotten. None invalidates a conclusion;
together they define how much weight the conclusions can bear.

1. **Amendment A2 rests on a post-hoc analysis.** The six-origin backtest that overturned the
   pre-registered trend decision was chosen *after* the E3/E4 result looked suspicious. It is not
   circular — the backtest measures level-prediction accuracy on the residual series, independent
   of the MAE it overrides — but it was not pre-registered. Two mitigations worth stating: the
   trigger was a contradiction visible inside the pre-registered output itself, and the direction is
   conservative, rejecting a treatment that *improved* the headline metric. Exposure: 0.7–1.6% of
   the December level.
2. **The backtest's residual definition contains a look-ahead.** The structural residual it
   extrapolates was defined with power-law and regression coefficients fitted over the *whole*
   training period, so each origin extrapolates a series partly defined by months after it. The
   coefficients are estimated on 46,659 rows and the EDA found them stable over time, so the
   distortion is judged small — but that is an assessment, not a measurement.
3. **E0–E4 have weaker archival pre-registration than E5–E9.** The experiment registry file was
   created before E5. The E0–E4 designs and criteria were stated in advance in the working record,
   but were written into a durable artifact only after their results existed. E1–E4 also lack
   explicit acceptance rows. No conclusion depends on this — those arms were rejected for being
   worse, not by a marginal threshold — but the archival status differs and should be stated.
4. **Every decision rests on a single decisive fold** of roughly 9,500 rows. Folds 1 and 2 are
   stability evidence, not second opinions. A different two-month window could rank close
   alternatives differently, as E1/E2's fold-dependent reversal showed directly.
5. **No hyperparameter tuning.** The model comparison used equal-budget library-style defaults with
   a shared estimator count and no early stopping, deliberately, so that algorithm capacity was not
   confounded with tuning effort. The consequence is that the selection is conditional: a tuned
   LightGBM or Random Forest might rank differently.
6. **Ablation scope is model-specific.** Every experiment after E0 ran on CatBoost alone (E7 aside,
   which ran on Random Forest and Linear Regression by design). None of those conclusions
   generalises to the other candidates without being measured there.
7. **The E9 cold-start figure is an upper bound, not a point estimate.** Masked-city rows degraded
   by 1.29% while the untouched control rows moved -1.22% — a single retrain's variance is the same
   size as the effect. The honest claim is "at most about 1–2%", not "1.29%".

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

## N1 — The split: time-based, rolling origin, decided on the last fold *(locked in Milestone 3)*

`validation.csv` covers 2025-11-01 → 2025-12-31, strictly after the training window, with zero
overlapping days. A random k-fold would let the model learn from the future and would not resemble
deployment at all.

**Locked design:** rolling origin, expanding training window, three folds, two-month horizon
matching the two-month prediction window.

| fold | train | validate | rows (train / validate) |
|---|---|---|---|
| 1 | Jan 1 → Apr 30 | May 1 → Jun 30 | 19,110 / 9,696 |
| 2 | Jan 1 → Jun 30 | Jul 1 → Aug 31 | 28,806 / 9,671 |
| 3 | Jan 1 → Aug 31 | Sep 1 → Oct 31 | 38,477 / 9,523 |

Two points worth making carefully in the report.

**Why three folds rather than one.** A single hold-out gives one measurement, and the EDA showed
this data has strong month-level regime structure — one window could easily be idiosyncratic.
Three folds cost three fits and give a stability signal for free.

**Why the decision rests on fold 3, and why that is not leakage.** The cutoff was chosen on
recency and horizon-matching grounds — it is the most recent data and gives a two-month hold-out.
The market-regime match was then *verified* rather than used to select:

| window | mean `market_index` | gap vs. deployment | KS vs. deployment |
|---|---|---|---|
| fold 1 (May–Jun) | 1.2910 | +39.3% | 0.9999 |
| fold 2 (Jul–Aug) | 1.0929 | +17.9% | 0.5369 |
| **fold 3 (Sep–Oct)** | **0.9259** | **-0.11%** | **0.053** |
| deployment (Nov–Dec) | 0.9269 | — | — |

Fold 1's KS of 0.9999 means its market distribution barely overlaps the prediction period, so its
error is evidence about model stability and nothing more. That distinction — a confirmation after
the fact versus a criterion used to choose — is the leakage point worth articulating, and stating
it explicitly demonstrates the difference is understood rather than stumbled into.

**Final model is retrained on all of `train-test.csv`** (Jan 1 → Oct 31) after selection, before
predicting the unlabelled period.

**Metric.** MAE in dollars is primary: interpretable, and robust to the ~1.41% of loads carrying
injected multiplicative noise (N7). RMSE is reported alongside because the scorer's own metric is
not disclosed and RMSE would be dominated by exactly that contamination — if the two disagree about
which model is best, the report says so rather than quietly picking one.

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

## N10 — The December scenario is feature-constrained by design *(superseded in part by N15)*

> **Update:** the conclusion below — that a second restricted model would be required — was
> overturned in Group D. `quote_signal` is rejected outright and `market_index` is recoverable by
> date lookup, so one model serves both outputs. The framing is kept because the *constraint* is
> real and belongs in the report; only the resolution changed. See N15.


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

## N17 — Geography: cities, not lanes, and the effect is regional

Measured on the structural residual (equipment, weight and `market_index` removed; sd 4.0%).

Origin and destination price levels span about ±3% and are extraordinarily stable — estimated on
the first and second halves of the year they agree at **r = 0.990**, against a shuffled-label null
whose 97.5th percentile is 0.278. The two city effects explain **37.1%** of the residual variance.

Lanes are the wrong unit. Of 4,013 lanes the median carries 10 loads and only 67 have 30 or more.
After removing both city effects, lane leftovers are 2.14× noise — real, but worth ~1.4% against
1.7% for a single city effect, estimated from ten observations rather than a thousand. Direction can
be ignored entirely: a lane correlates 0.839 with its reverse, mean gap 1.25% against a 2.89%
spread. Worth remarking on in the report, since a real freight market would show a
headhaul/backhaul asymmetry and this one does not.

The cold-start angle is the nicest part: origin price level correlates **-0.858 with latitude**
(southern expensive, northern cheap), so latitude alone captures roughly three quarters of the
city-effect variance. The eight unseen cities still carry coordinates, so the 12.06% of the
prediction set that no city encoding can reach gets a principled regional fallback. State it as
**partial mitigation**, not a solution: the remaining quarter of the variance is exactly the
city-specific part, and how well the fallback actually prices unseen cities is settled by the
Milestone 5 masking check.

## N18 — The quarter-end effect, and how it was nearly wrong twice

A good "how the analysis was actually done" story for the report.

The pattern first appeared in Group C as a Flatbed *premium over Dry Van* spiking in March, June and
September. Two problems had to be cleared before it could be believed. It was measured as a premium,
which is blind to the baseline moving — and the December scenario is Dry Van, so the baseline is
what matters. And the quarter-end months {3, 6, 9} are a strict subset of the `quote_signal` mirror
months {1, 2, 3, 6, 9}, so a generator artifact could have masqueraded as seasonality. A third
problem then appeared: it was confounded with a time trend, since January and February were the
comparison group and are the earliest months in a rising series.

Fitting trend and quarter-end together separates them cleanly: quarter-end **+1.98%** overall
(t = 57.1), **+1.17% for Dry Van** (t = 26.1), Flatbed +3.84%, Reefer +2.44%. The neighbour
comparison, which cancels a slow trend by construction, agrees: March +1.88%, June +2.30%,
September +1.83%. And it is the third month of a quarter specifically — month-of-quarter effects
are -0.53%, -0.95%, +1.65%. January and February show no lift, which rules out the regime confound.

**December is a quarter-end month**, so omitting this feature would print a chart ~1.2% low.

## N19 — What actually shapes the December chart

Worth a short section, since the chart is a graded deliverable and its shape needs an explanation
rather than an assertion. The route, equipment and weight are fixed, so only date effects move it:

- **The weekly oscillation is `market_index`, not day-of-week pricing.** The index swings ±12.9%
  across December (0.831 to 1.045, trough Sunday/Monday, peak Thursday). The day-of-week effect on
  price, once the index is removed, is -0.19% to +0.24% — nothing. The ±7-day peaks in the
  lead/lag analysis were the index's own cycle.
- **The level carries a +1.17% quarter-end lift** (Dry Van).
- **And an unexplained upward drift of +0.60% per 30 days** — see N20.

## N20 — The drift, and the honest limitation to state

The structural residual drifts upward at +0.60% per 30 days (Spearman +0.46). It survives excluding
the quarter-end months and it is not leftover market seasonality — monthly residual level correlates
+0.034 with the monthly index. Over ten months it accumulates to about +6%.

This is a real limitation worth stating rather than hiding: **tree models cannot extrapolate a
trend.** Given a date feature they predict the last level they saw, so December predictions **may**
be biased low. Phrase it as a risk, not a number — the drift in the data is measured, its effect on
predictions is not, and no model exists yet to check it against. The alternative — detrending and
adding the trend back — means explicitly extrapolating beyond the data, which carries its own risk.
Milestone 5 measures the hold-out bias and decides; whichever way it goes, the report should say
which and why.

## N22 — Why the primary model comparison is untuned

Include verbatim in the model-comparison section:

> "Hyperparameter tuning was intentionally excluded from the primary comparison to avoid conflating
> algorithm capacity with tuning effort. Only the selected model is tuned as a separate final step."

Supporting detail if challenged: all four models run on library defaults with the iteration count
equalised across the three tree models, and **no early stopping** — stopping on a fold's validation
set would make that fold part of training. Every ablation changes exactly one component, and every
comparison is decided on fold 3 against twice the standard error of the *paired* difference, so
differences smaller than that are reported as "not separable" rather than as a winner.

## N21 — Marginal drift metrics would have missed the biggest problem

Strong closing point for the data-quality or limitations section, because it is a criticism of a
standard practice rather than a finding about this dataset.

The train/validation drift table:

| feature | median shift | KS | PSI | verdict |
|---|---|---|---|---|
| `distance` | +0.03% | 0.007 | 0.0006 | stable |
| `weight` | -0.52% | 0.010 | 0.0005 | stable |
| `market_index` | **-12.59%** | **0.483** | **0.4994** | significant |
| `quote_signal` | -0.22% | 0.046 | 0.0407 | stable |

Only `market_index` drifts, which is already risk R2 — and it drifts *within* the training support,
so trees interpolate rather than extrapolate.

The point worth making: **`quote_signal` is rated one of the most stable columns in the dataset, and
it is the feature we rejected outright.** Its histogram is unchanged between the two periods while
its relationship to price inverts and then disappears entirely. PSI and KS compare distributions,
not relationships, so a drift dashboard would have waved it straight through. What caught it was
measuring the feature's relationship to the *other features* — the regime fingerprint in N14 — which
is a different kind of monitoring than the usual one.

## N23 — Almost all of the error is the injected population *(exploratory / descriptive)*

The strongest single table in the report. On fold 3, using the selected pipeline:

| population | rows | share | MAE | RMSE | share of squared error |
|---|---|---|---|---|---|
| injected noise | 144 | 1.51% | \$3,750.07 | \$5,135.05 | **97.55%** |
| clean | 9,379 | 98.49% | **\$71.43** | **\$100.83** | 2.45% |

And the largest errors are *entirely* that population — of the 10, 25 and 50 worst predictions,
**100% are injected-noise rows** in every case. Not one genuine mispricing appears among them.

Two consequences worth stating plainly. The headline MAE of \$127.06 and RMSE of \$639.33 are
dominated by rows no model could price; on everything else the model is at \$71 MAE and \$101 RMSE.
And the irreducible-floor claim made in N7 is no longer an inference from the data's structure — it
is a direct observation about where this model's error actually sits.

## N24 — The remaining bias is a uniform level shift, not a weakness anywhere *(exploratory / descriptive)*

Bias as a percentage of the mean rate, by segment on fold 3:

| dimension | range across segments |
|---|---|
| distance (6 buckets) | -2.79% to -4.52% |
| equipment (3) | -3.48% to -4.04% |
| weight (4 quartiles) | -3.87% to -4.03% |
| market_index (4 quartiles) | -3.45% to -4.52% |

Calibration says the same thing from the other direction: the ratio of actual to predicted is
1.03–1.05 across **all ten** prediction deciles, with no drift at the top of the range.

So after the smearing correction, what remains is a flat ~4% under-prediction that applies to
everything equally — which is exactly the signature of the R10 drift and not of a model that is bad
at some particular kind of load. The time profile inside the fold agrees: September -3.35%,
October -4.48%.

**For the report:** this is the evidence that R10 is a level problem, correctly left as an accepted
limitation rather than patched per-segment.

## N25 — The log-target decision holds up on the fitted model *(exploratory / descriptive)*

Decision C1 rested on the raw data showing constant relative error. The fitted model reproduces it:

| distance bucket | sd of log residual | sd of dollar error |
|---|---|---|
| 0–250 | 0.14 | \$105 |
| 250–500 | 0.18 | \$269 |
| 500–1,000 | 0.16 | \$366 |
| 1,000–1,500 | 0.16 | \$690 |
| 1,500–2,500 | 0.16 | \$980 |
| 2,500–3,500 | 0.11 | \$818 |

Relative error is flat while absolute error grows nine-fold. A modelling decision made from the raw
data, confirmed after the fact on the model itself.

## N26 — The model learned the structure the EDA documented *(exploratory / descriptive)*

The most persuasive explainability result available, because the EDA measured these effects from
the data *before any model existed*. SHAP contributions from the final model, converted from log
space to percentage effects:

| effect | EDA measured | model learned | difference |
|---|---|---|---|
| Flatbed premium over Dry Van | 8.30% | 8.25% | -0.05pp |
| Reefer premium over Dry Van | 13.00% | 12.41% | -0.59pp |
| weight, lightest to heaviest decile | 7.60% | 7.79% | +0.19pp |
| market_index, lowest to highest decile | 6.40% | 6.50% | +0.10pp |
| quarter-end lift | 1.98% | 2.28% | +0.30pp |
| origin city spread | 6.40% | 6.47% | +0.07pp |

All six within 0.6 percentage points. The model is not fitting something incidental; it recovered
the documented price structure.

**The city result needed a correction, and the correction is itself the finding.** Measured against
the `pickup` categorical alone, the model appeared to have learned almost nothing about cities
(0.83% against 6.40%). It had — through **latitude**: `pickup_lat` carries roughly eight times the
mean |SHAP| of `pickup` itself. Once origin-side contributions are summed the match is near-exact.

That is the mechanism behind the R4 mitigation, observed directly rather than inferred: the model
prices a city by where it is, not by which city it is, which is precisely why an unseen city still
gets a sensible price and why E9 found the cold-start cost bounded at 1–2%.

## N27 — Only one input shapes the December curve *(exploratory / descriptive)*

The scenario fixes route, equipment and weight, so the curve is pure date effect. Of the fourteen
features, exactly **one input varies across the 31 days: `market_index`**. `quarter_end` is `True`
for every December day and contributes a constant +1.4% level; everything else is fixed.

A measurement caveat worth carrying: several constant features show non-zero SHAP spread across the
days. That is SHAP attributing interactions, not independent variation — a feature whose own value
never changes cannot shape the curve. The `input_varies` column in `reports/explainability.md`
makes the distinction explicit, after a first version of this analysis conflated the two.

---

## Deliverable checklist

- [ ] `validation_predictions.csv` — `load_id,predicted_rate`, 12,000 rows, all positive
- [ ] Completed December CSV — original seven columns, in order, one row per December day
- [ ] December chart rendered via `score.py`
- [ ] Report PDF/DOCX covering split strategy + the chart
- [ ] Repository with run instructions
