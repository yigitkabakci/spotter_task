# Feature Decision Log

Running record of what goes into the model and why. Updated at the end of every EDA section;
this is the input to feature engineering in Milestone 4.

Confirmed and Candidate entries carry **Recommendation / Confidence / Evidence / What would
change my mind**. In Milestone 5 each "what would change my mind" becomes an actual check — if
the condition fires, the decision is reopened rather than quietly kept.

Last updated: end of EDA Group D (Milestone 2).

---

## Confirmed

### C1 — Model the target as `log(posted_rate)`

- **Recommendation:** Fit on the log target; exponentiate before reporting so errors stay in dollars.
- **Confidence:** High
- **Evidence:** Three independent confirmations that the pricing process is multiplicative.
  (1) Coefficient of variation is flat at 0.21–0.29 across every distance bucket above 250 miles
  while absolute residuals fan out with distance. (2) The equipment premium is constant across
  haul length — Reefer 12.73%–13.13%, Flatbed 8.06%–8.78% from the shortest bucket to the longest.
  (3) The weight curves for the three equipment types are parallel (+7.6% / +7.8% / +7.3% lightest
  to heaviest), so the effects compose as multipliers. Supporting: raw skewness 1.90 and excess
  kurtosis 13.3 fall to -0.49 skew in log space; log-log correlation with distance 0.967 vs. 0.909.
- **What would change my mind:** Worse MAE on the chronological hold-out than a raw-target model,
  or systematic under-prediction of high-value loads after back-transformation (retransformation
  bias large enough to need a smearing correction).

### C2 — `distance` is the primary feature, used as-is

- **Recommendation:** Feed raw `distance`. No transformation for tree models.
- **Confidence:** High
- **Evidence:** Spearman 0.976 with the target; power-law fit `rate ≈ 5.21 × distance^0.871`
  explains the bulk of the variation. Trees model the curvature natively.
- **What would change my mind:** A linear baseline materially outperforming trees, which would
  argue for feeding `log(distance)` instead.

### C3 — Repair `weight` with `abs()`, keep every row, retain the sign as a feature

- **Recommendation:** `weight := abs(weight)`, plus a binary `was_weight_negative`.
- **Confidence:** High
- **Evidence:** 292 negative rows (0.61%). Their `|weight|` distribution is indistinguishable from
  the positive rows (mean 31,724 vs. 31,415, identical quartiles, same 5,000/47,500 bounds) and
  their mean target, distance, market_index and quote_signal are unchanged. Not clustered on
  pickup (p=0.84), delivery (p=0.75), equipment or month after multiple-comparison correction,
  and not a corrupted batch (uniform along `load_id`, KS p=0.056; 2 adjacent pairs vs. ~1.8
  expected).
- **What would change my mind:** `was_weight_negative` showing real predictive power — that would
  mean the corruption carries information and the repair is hiding something.

### C4 — No geometry-derived features

- **Recommendation:** Reject great-circle distance, bearing, circuity and detour features. lat/lon
  may serve only as coarse regional identifiers.
- **Confidence:** High
- **Evidence:** Coordinates are approximate (Philadelphia at lon -72.97 vs. the true -75.16) and
  `distance` is floored at exactly 70 miles. On short lanes the two disagree wildly —
  Shreveport→New Orleans reports 70 mi against a 7.3 mi great-circle, circuity 9.6 — precisely
  where rate-per-mile is most volatile. Median circuity of 1.18 is realistic, so they agree only
  in aggregate.
- **What would change my mind:** Nothing available in this dataset; the coordinates would have to
  be replaced with accurate ones.

### C5 — No filtering on weight magnitude

- **Recommendation:** Do not treat weights above the 45,000 lb legal payload as invalid.
- **Confidence:** High
- **Evidence:** The column is clipped to `[5,000, 47,500]` by the data generator — 1,191 rows sit
  exactly on the upper bound and none fall below the lower one. The 2,345 rows above 45,000 lb are
  an artifact of that cap.
- **What would change my mind:** Nothing; this is a property of the data, not a judgement call.

### C6 — `equipment` as a categorical feature, with no distance interaction

- **Recommendation:** Include `equipment`. Do not add an equipment × distance interaction.
- **Confidence:** High
- **Evidence:** Distance-adjusted premium over Dry Van is +8.3% for Flatbed and +13.0% for Reefer,
  and it barely moves with haul length — Reefer stays within 12.73%–13.13% and Flatbed within
  8.06%–8.78% across every distance bucket. Highest mutual information of any feature against the
  distance-adjusted target (0.363, next best 0.107). Mix is stable train → validation
  (56.7/25.1/18.2% vs. 56.5/25.4/18.1%, chi2 = 0.60, p = 0.739).
- **What would change my mind:** The Mar/Jun/Sep spike in the Flatbed premium turning out to be a
  real quarter-end effect (Group E) — that is a time interaction, not a distance one, and would
  add a temporal feature rather than change this entry.

### C7 — `weight` (repaired) as a feature, with no equipment interaction

- **Recommendation:** Include repaired `weight`. No weight × equipment interaction term.
- **Confidence:** High
- **Evidence:** The distance-adjusted rate rises monotonically across weight deciles from 0.952 to
  1.025 — a +7.6% spread, comparable to the Flatbed premium — flattening above ~40,000 lb where the
  top two deciles are indistinguishable (+7.52%, +7.59%). Weight is uncorrelated with distance
  (Spearman 0.004) while correlating 0.326 with the distance-adjusted rate, so it is independent
  information rather than a proxy. The per-equipment weight curves are parallel (+7.6% / +7.8% /
  +7.3%), so weight and equipment compose as separate multipliers.
- **What would change my mind:** A measurable gain from an explicit interaction term on the
  chronological hold-out would reopen the separability claim.

### C8 — `market_index`, joined by date

- **Recommendation:** Include the same-day `market_index`. For the December scenario, look the
  value up by date from `validation.csv` rather than training a second model. No lag features.
- **Confidence:** High
- **Evidence:** It is a genuine market-level quantity — 97.8% of its variance is between days,
  within-day std 0.0249 against a between-day spread of 0.1665. The rate responds
  contemporaneously: lead/lag correlation peaks at lag 0 (0.688); the secondary peaks at ±7 days
  (0.638, 0.687) are day-of-week seasonality, not a lagged response. The response is monotone and
  multiplicative — binned into deciles, the distance-adjusted rate rises from 0.9685 to 1.0307,
  a +6.4% lift. It adds **+8.6 points of R²** to the descriptive decomposition of
  `log(rate_ratio)` (0.6224 → 0.7081), the single largest contribution after equipment and weight.
  All 31 December dates appear in `validation.csv` with at least 159 non-null values each, so the
  daily mean has a standard error of 0.00177 against a between-day spread of 0.0713 — recovery by
  date lookup is precise to three orders of magnitude better than the signal it carries.
- **What would change my mind:** The regime shift biting harder than expected — if hold-out error
  concentrates on the lowest `market_index` decile, the feature is extrapolating and may need
  clipping or removal. Also: if the date-lookup for December is judged to overstep, the fallback is
  a second restricted model, which the decomposition says costs 8.6 points of explained variance.

---

## Candidate

### D1 — Categorical encoding for city / lane, with an explicit unseen path

- **Recommendation:** Native categorical handling (LightGBM/CatBoost) or target encoding with a
  defined fallback for unseen categories. **This entry now carries the whole mitigation for R4** —
  the decision is that no city-holdout validation protocol is added; the primary split stays purely
  time-based. Verification is a single one-off robustness check in Milestone 5 after the final
  model is chosen (mask a few cities, measure the error difference), not a new CV grid.
- **Confidence:** High that a fallback is required; **Low** on which encoding wins.
- **Evidence:** 8 of 72 cities appear only in `validation.csv`, and they touch **1,447 rows —
  12.06% of the prediction set**. They enter on 2025-11-01 and persist, with every other
  characteristic matching the rest of validation.
- **What would change my mind:** If lane-level information adds little over `distance` +
  `equipment`, the whole question collapses and plain equipment encoding suffices.

### D5 — Temporal features from `date`

- **Recommendation:** Expect day-of-week and seasonality features; specifics pending Group E.
- **Confidence:** Medium
- **Evidence:** `market_index` is strongly seasonal (0.93 January → 1.30 May → 0.89 September),
  so time carries real structure. Day-of-week seasonality is now visible directly: the lead/lag
  correlation between the daily index and the distance-adjusted rate shows secondary peaks at ±7
  days (0.638, 0.687) against troughs at ±3–4 days, and the recoverable December daily index
  oscillates on a clean weekly cycle. The December scenario varies *only* by date, making temporal
  features the sole driver of that chart.
- **What would change my mind:** A flat December chart would suggest the model has learned no
  usable temporal signal, forcing a rethink.

---

## Rejected

### X1 — `quote_signal`

- **Recommendation:** Exclude entirely. Do not include it, do not include a regime-indicator
  version of it.
- **Confidence:** High
- **Evidence:** It is a load-level quantity (only 19.7% of its variance is between days), and it
  switches behaviour on month boundaries between three regimes:

  | regime | months | Reefer/Dry Van | Flatbed/Dry Van | ρ vs. weight | ρ vs. distance | rows reproducing the rate ±2% |
  |---|---|---|---|---|---|---|
  | Mirror | Jan, Feb, Mar, Jun, Sep | 1.12–1.15 | 1.07–1.11 | +0.19 to +0.21 | -0.76 to -0.79 | 92–94% |
  | Inverted | Apr, May, Jul, Oct | 0.87–0.89 | 0.91–0.93 | -0.20 to -0.24 | +0.77 to +0.79 | 7–7.1% |
  | Null | Aug, **Nov, Dec** | 1.00 | 0.99–1.00 | ~0.01 | ~0.01–0.02 | 9.9% (Aug) |
  | *realised rate/mile* | *reference* | *1.1297* | *1.0848* | *+0.199* | *-0.7357* | — |

  In mirror months `quote_signal` **is** the realised rate per mile, matching the reference on all
  four statistics. In inverted months every sign is flipped. The fingerprint requires no target, so
  it runs on `validation.csv`: **November and December are both null-regime**, returning 0.9986 /
  1.0004 on the equipment ratios and ~0.01 on both correlations. In the period actually being
  scored, the feature is verifiably noise.

  This also explains why mutual information (0.107, sign-blind) and the linear decomposition
  (+0.0004 R², a single coefficient averaging +0.78 and -0.78) disagreed so sharply. Excluding it
  costs nothing measurable: with `market_index` present it adds +0.0018 R².

- **Why rejection rather than conditional use:** Keeping it is worse than neutral. Nine of ten
  training months carry a strong relationship — four of them inverted — that does not exist in the
  two months being predicted. Rejection also keeps the Milestone 3 split clean: a model relying on
  it would need an August-like (null-regime) hold-out, which fights a recency-based cutoff.
- **What would change my mind:** A Milestone 5 comparison in which a model including
  `quote_signal` beats one without it **on August specifically** — August being the only
  null-regime training month and therefore the only honest proxy for the prediction window. Absent
  that, the decision stands. A finding that the regime is predictable *forward* in time (it is not:
  the switch dates show no periodicity across 2025-04-01, 06-01, 07-01, 09-01, 10-01) would also
  reopen it.

| Feature / choice | Why |
|---|---|
| Great-circle distance, bearing, circuity, detour ratio | Coordinates are approximate and `distance` is floored at 70 mi (C4) |
| Rate-per-mile as the model target | Distance errors would compound and the metric stops being interpretable; RPM stays an analysis lens only |
| Dropping the 292 negative-weight rows | The values are recoverable; discarding 0.6% of rows for a fixable sign flip is a bad trade (C3) |
| Filtering weights above 45,000 lb | Artifact of the generator's clip, not a data error (C5) |
| Forcing the distance relationship through the origin | Descriptive fit implies a \$268 base charge at zero miles |
| equipment × distance interaction | Premium is constant across haul length (Reefer 12.73–13.13%, Flatbed 8.06–8.78%) |
| weight × equipment interaction | Per-equipment weight curves are parallel (+7.6% / +7.8% / +7.3%) |

---

## Unknown

| Question | Resolved in |
|---|---|
| Outlier policy: robust loss on all data vs. excluding the 2× population from training | Milestone 5, by measured comparison on the chronological hold-out |
| ~~Whether a second model is needed for the December feature subset~~ | **Resolved in Group D — no.** `quote_signal` is rejected outright, and `market_index` is recoverable for all 31 December dates by lookup from `validation.csv` |
| Which categorical encoding wins for city / lane | Milestone 4 |
| Whether the Mar/Jun/Sep Flatbed premium spike is real quarter-end seasonality | Group E |
| Imputation strategy for `weight` and `market_index` under a doubled missing rate | Milestone 4 |
