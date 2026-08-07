# Protocol Amendments

The Milestone 5 experiment matrix was pre-registered before any model was trained
(`reports/eda_to_engineering.md` and the Milestone 5 design). Deviations from it are recorded
here, with the trigger stated, so the difference between pre-registered analysis and amended
analysis stays visible in the final report.

The bar for an amendment: a **measured confound** that makes an experiment fail its own
one-variable-at-a-time requirement. Never a disappointing number.

---

## A1 — E3/E4 (trend handling) moved ahead of the re-run of E1/E2 (outlier policy)

**Date:** during Milestone 5, immediately after E1/E2 completed.

**Status of the original result:** retained, not replaced. `reports/outlier_ablation.md` keeps the
pre-registered E1/E2 numbers, labelled *Confounded — superseded pending trend adjustment*.

### Trigger

A previously unknown confound, discovered in the E1/E2 output itself — **not** a performance
disappointment. The pre-registered decision rule (fold 3 decides) had already produced a clear
verdict: arms B and C both lost, so the reference stood. The amendment is not an attempt to
overturn that.

What forced it was the fold-dependent reversal:

| arm | fold 1 | fold 2 | fold 3 |
|---|---|---|---|
| A (reference) | 127.47 | 120.52 | **147.46** |
| B (exclude outliers) | 108.89 | 115.23 | **153.65** |
| C (robust loss) | 108.19 | 115.26 | **158.97** |

Arms B and C beat the reference by 12–15% on folds 1 and 2 and lose on fold 3. A sign flip of that
size is not sampling noise, and the mechanism is visible in the bias column: both arms pull
predictions toward the conditional median, deepening an under-prediction that is already largest on
fold 3 (bias -121.03 for A against -130.35 for B and -135.78 for C).

That means E1/E2 measured outlier policy **on top of an uncorrected trend**, so the arms differed
by more than the one component the design requires. The experiment failed its own standard.

### Amendment

1. Run E3/E4 (trend handling) before re-running E1/E2.
2. Re-run E1/E2 **exactly once**, on the selected trend treatment. Not iteratively, and not until a
   preferred answer appears.
3. Report the original and amended results **side by side**; neither replaces the other.
4. The final report distinguishes pre-registered results from amended sensitivity analysis
   explicitly.

### Interpretation rules, fixed in advance

- If the amended conclusion **matches** the original (reference wins), that strengthens confidence:
  the decision survives removing the confound.
- If it **changes**, both are reported, with the amendment attributed to the measured confound
  rather than to a search for better numbers.

### Resolution — no re-run was required

Amendment A2 selected **T0** (no trend treatment) as the primary pipeline. T0 *is* the
configuration E1/E2 already ran under, so the re-run required by this amendment would reproduce
the original numbers exactly. Confirmed empirically rather than assumed: E1/E2's reference arm and
E3/E4's T0 arm were separate executions and returned identical values on fold 3 — MAE \$147.46,
bias -\$121.03.

The original E1/E2 conclusion therefore stands as the final result: **arm A (squared loss, all
training rows) wins**. The confound that triggered this amendment was real and its mechanism still
explains the fold-dependent reversal; what changed is that no trend correction survived scrutiny,
so the "uncorrected trend" the arms sat on top of is also the final pipeline.

Residual uncertainty, recorded rather than resolved: arms B and C won on folds 1 and 2 and lost on
fold 3. The decision follows the pre-registered rule, but the margin is regime-dependent, and if
the deployment period behaves more like fold 2 than fold 3 the ranking could differ. Noted in R5.


Worth stating plainly in the report: this contradicts the recommendation made in EDA Group B, where
robust-loss-on-everything was put forward as the likely winner with Medium confidence. The
measurement overrode the recommendation, which is what the "what would change my mind" line in
risk R5 existed to permit.

---

## A2 — T0 (no trend treatment) selected, overriding the pre-registered fold-3 rule

**Date:** during Milestone 5, after E3/E4 completed.

**Status of the original result:** retained. `reports/trend_ablation.md` keeps the E3/E4 numbers
unchanged; by the pre-registered rule they select T1 or T2.

### Trigger

Not a performance disappointment — both trend arms *passed* the pre-registered criterion on fold 3,
reducing MAE by 33–54x the paired standard error and shrinking the bias. The amendment was
triggered by a **measured property of the decision procedure itself**.

A six-origin backtest of the underlying assumption — fit the residual trend on everything before an
origin, extrapolate two months, compare against assuming the level stays flat:

| origin | horizon | actual | trend error | flat error | winner |
|---|---|---|---|---|---|
| 2025-04 | Apr–May | -1.14% | 2.70pp | 0.48pp | flat |
| 2025-05 | May–Jun | +1.03% | 0.78pp | 2.08pp | trend |
| 2025-06 | Jun–Jul | +1.55% | 0.88pp | 2.69pp | trend |
| 2025-07 | Jul–Aug | +0.31% | 2.82pp | 0.72pp | flat |
| 2025-08 | Aug–Sep | +1.65% | 1.19pp | 0.10pp | flat |
| **2025-09** | **Sep–Oct** | **+2.75%** | **0.32pp** | 2.46pp | trend |

Trend extrapolation won 3 of 6. Mean absolute error 1.45pp against 1.42pp for assuming a constant
level; worst case 2.82pp against 2.69pp. There is no measurable advantage.

Decisively: **fold 3 is the single most favourable of the six origins** for this assumption
(0.32pp, the best result in the table), and fold 2 is the worst (2.82pp). The large fold-3 gain in
E3/E4 was not evidence that trend extrapolation works — it was the luckiest draw.

Supporting numbers: fold-mean MAE is 131.8 (T0), 131.2 (T1), 145.4 (T2) — no average benefit and
much higher variance. The drift cannot be verified in the prediction window at all, because it is
by construction the part of the price the features cannot express and `validation.csv` has no
labels; features alone imply only a +0.36% level change. And the whole decision moves the December
chart by 0.7% (T1) to 1.6% (T2).

### Amendment

Select **T0** for the primary pipeline. The time index stays off by default, so no pipeline code
changes — `build_features(include_time_index=False)` remains the path every experiment used.

### Methodological consequence

Recorded in `feature_decision_log.md`: the fold-3-is-decisive rule was validated for *distributional
similarity* (E0, KS test on `market_index`), and that validation does not transfer to a
*directional extrapolation* decision. Single-fold decision rules must be validated against the kind
of decision they are being used for.

### What this does not resolve

R10 stays open as an **accepted limitation**, not a solved problem. The drift is real and measured;
no treatment was robust enough to justify inclusion. December predictions may still be biased low.

---

## Note on numbering

There is no A3. One was proposed after E7a — to reopen model selection once Random Forest with
target encoding proved indistinguishable from CatBoost on fold 3 — and withdrawn before it was
written, on the grounds that E7 was pre-registered as an explanatory ablation and does not carry
selection authority. The withdrawal is recorded here so the gap in numbering is not read as a
missing document.
