# Loom Notes

Talking points for the 2–3 minute walkthrough, collected during the work so the script is
assembled rather than written from scratch at the end.

Required coverage: EDA findings, data-quality issues, model reasoning, split approach, code
walkthrough.

**EDA content frozen at the end of Milestone 2.** Model results and the code walkthrough are added
as Milestones 3–5 complete.

---

## Time budget (2:30 target)

| Segment | Time | Content |
|---|---|---|
| Framing | 0:15 | What is predicted, and why the split is the interesting part |
| Data quality | 0:40 | The two real problems, the two false alarms, the cold-start |
| Split strategy | 0:30 | Time-based cutoff and why random k-fold is wrong here |
| Modelling | 0:40 | Log target, model comparison, outlier policy |
| Code walkthrough | 0:25 | Package layout, config, one-command reproduction |

Everything below is raw material — trim to fit, do not try to say all of it.

---

## Openers worth using

- "The data is clean structurally — no duplicates, no gaps, IDs line up with the submission
  template. The interesting problems are all statistical."
- "Two of the things that looked like data-quality problems turned out to be false alarms, and I
  think ruling those out is as much a part of the job as fixing the real ones."

## Data quality — say these

- **Negative weights.** 292 rows with negative weight. Rather than dropping them, I checked
  whether the corruption was clustered — by city, equipment, month, and by position in the file,
  in case it was a corrupted batch. It was not clustered on any of them, and the absolute values
  matched the rest of the distribution exactly. So the sign was flipped, `abs()` recovers the true
  value, and I kept all 292 rows and stored the sign as a feature so nothing is lost.
- **False alarm one.** 2,345 loads exceed the legal payload — but the column is clipped at 47,500
  pounds by whatever generated the data, with over a thousand rows sitting exactly on the cap. Not
  an error, and filtering on it would have thrown away real loads.
- **False alarm two.** Circuity — reported distance over great-circle distance — reaches 9.6 on
  some lanes, which looks broken. It is not: those are short lanes where distance is floored at 70
  miles, and the coordinates in this dataset are approximate, so the great-circle number is
  meaningless at that range. The median is 1.18, which is exactly what real road networks give.
  The useful consequence is that I do not build any features from the coordinates.

## The finding to lead with (revised — this now outranks the 1.4% noise story)

**`quote_signal` is the answer half the year, the exact opposite of the answer for another four
months, and pure noise in exactly the two months I have to predict.**

Tell it as the sequence it actually was:

1. "`quote_signal` looked like a rate per mile — same scale, mean 2.06 against a realised median
   of 2.15. And multiplying it by distance reproduces the posted rate with a median error of \$56.
   So my first thought was that it might be derived from the target."
2. "But the ratio was too noisy overall for that — three times worse than using distance alone. So
   both readings were true, which meant I was averaging over two different things."
3. "Broken down by month: in January, February, March, June and September it reproduces the rate
   for 93% of loads. In April, May, July and October, for 7%. The switches land exactly on month
   boundaries."
4. "Then the part that decided it. If `quote_signal` really is the rate per mile in those months,
   it has to carry the same structure the rate does — the Reefer premium, the weight effect, the
   way rate per mile falls with distance. It does. And in the other four months every one of those
   signs is *flipped*. It is not noise there, it is inverted."
5. "That test uses no target at all, only feature columns — so I could run it on the validation
   set. November and December come back completely flat: equipment ratio 1.00, correlations 0.01.
   The whole prediction window is in a third regime where the feature means nothing."
6. "So I dropped it. Not because it did not help — because nine of ten training months contain a
   strong relationship, four of them backwards, that does not exist in the two months I am scored
   on. Keeping it would be worse than neutral."

If there is time, the punchline about method: "mutual information rated this feature highly and a
linear fit rated it at zero, and both were right — MI is blind to sign, and a single coefficient
averages +0.78 and -0.78 to nothing. The disagreement between the two was the clue."

## The December constraint — resolved, and worth saying so

"For most of the EDA I assumed the December chart would need its own model, because that file only
has six columns and `market_index` is not one of them. Then I checked: `validation.csv` covers the
same December and does have it, and the index is a daily quantity — 98% of its variance is between
days rather than within them. So all 31 dates are recoverable by lookup, with a standard error
three orders of magnitude below the signal. One model serves both outputs. I flag it in the report
as a judgement call rather than hiding it, because it is provided data used at its natural
granularity, not something fitted on the validation set."

## Second finding — data quality (use if there is time after the `quote_signal` story)

**About 1.4% of the loads are injected noise, and they are cleanly separable.**

Say it like this: if you measure every load against what its own distance predicts, the ratio sits
in a very tight band — 1st percentile 0.84, 99th 1.21. Then there is a gap with *nothing in it*,
and a separate population starting at roughly 2× and 0.5×. Not one load falls between 1.5× and
2.0×. It is 676 loads, near-symmetric — 340 high, 336 low — spread evenly across months and
equipment types.

Two consequences worth saying out loud:

1. That noise is unlearnable by construction, so the goal is to stop it distorting the fit, not to
   predict it.
2. The validation set almost certainly contains the same 1.4%, and I cannot identify which rows.
   So part of the final error is structurally irreducible, and the metric should be read that way.

If there is room for one more sentence, this is the sharpest: "the standard drift check would have
missed the `quote_signal` problem completely — its PSI is 0.04, one of the most stable columns in
the dataset. Drift metrics compare distributions, not relationships."

## Split strategy — the reasoning, not just the choice

- Validation is strictly after training in time, so a random k-fold would let the model learn from
  the future. The internal split has to be chronological to resemble deployment.
- Candidate cutoff 2025-09-01: most recent data, and a two-month hold-out matching the two-month
  prediction horizon.
- Worth mentioning as a leakage point: September and October also happen to carry a market regime
  close to the validation window. That is a *confirmation*, not the reason — picking a cutoff
  because it reproduces the validation set's feature distribution would itself be leakage.

## Explaining the December chart (have this ready — they will ask)

"The chart fixes the route, the equipment and the weight, so everything you see is date effects.
The week-to-week zigzag is the market index, which swings about 13% across December — it troughs
Sunday and Monday and peaks Thursday. It is *not* a day-of-week pricing effect; once I remove the
index, the whole weekly swing in price is about a fifth of a percent. On top of that there is a
quarter-end lift of about 1.2% for Dry Van, and December is a quarter end."

Follow with the honest limitation: "There is also an unexplained upward drift of about 0.6% a
month that the market index does not account for. Tree models cannot extrapolate a trend — they
predict the last level they saw — so my December numbers may be biased low. I measured that on the
hold-out rather than guessing at it, and I chose this deliberately over extrapolating past the
data. It is in the report as a limitation."

## The geography finding worth 20 seconds

"Cities have their own price levels, worth about plus or minus 3%, and they are extremely stable —
if I estimate them on the first half of the year and again on the second, they correlate at 0.99,
against about 0.28 for shuffled labels. Lanes are the wrong unit: there are 4,000 of them with a
median of ten loads each, and once you account for the two endpoint cities there is very little
left. And the city effect turns out to be geographic — it correlates -0.86 with latitude, southern
origins expensive, northern cheap. That gives me a fallback for the unseen cities, because they
still have coordinates — partial cover rather than a fix, and I check how well it actually works
when I evaluate the model."

## The cold-start number

Eight cities appear only in validation — including Chicago. That sounds small until you count
rows: they touch 12% of the prediction set. One row in eight involves a city the model has never
seen, which turns the encoding choice from a detail into a design constraint.

## The methodology point worth making

Say this one if there is room — it shows judgement rather than just output:

"Two features looked useless — `quote_signal` and `market_index` both had weak correlation with
the rate. But that is because distance dominates the target so completely that it hides everything
else. When I measured mutual information against the *distance-adjusted* rate instead, the
ordering inverted: equipment first, then `quote_signal`, ahead of weight. `quote_signal` was
nearly written off, and it is actually the second most informative feature I have. The sanity
check is that distance itself drops to almost zero on the adjusted target, which is exactly what
should happen."

## Modelling reasoning

- **Log target, and the reason is not skewness.** Relative error is constant across distance
  buckets while absolute error grows — that is the definition of a multiplicative process. I have
  three independent confirmations of it: constant relative error across distance, an equipment
  premium that stays flat across haul length (Reefer +13%, Flatbed +8%, barely moving from 250 to
  3,000 miles), and weight curves that run parallel across all three equipment types. Three
  effects that all compose as multipliers — that is a claim about how pricing works, not a
  distribution patch.
- **Pricing is a power law**, `distance^0.87`, which is economies of scale: \$2.75 a mile under 250
  miles, \$1.87 beyond 2,500.
- **Outlier policy was measured, not assumed** — robust loss on all the data versus excluding the
  contaminated population, compared on the chronological hold-out.

## Code walkthrough

- `config.yaml` is the single source of truth — paths, seed, split. No magic numbers in code.
- `src/freight_rate/` is an installable package; `scripts/` are thin CLI entry points; notebooks
  are for exploration only and never imported by the pipeline.
- `data.py` deliberately does nothing but read files — no cleaning, so no assumption sneaks in
  ahead of the evidence. Constraints discovered in EDA are written into `features.py` as docstring
  notes before any feature code exists.
- `reports/` carries the running decision log, risk register and report notes — the reasoning is
  version-controlled alongside the code.

## Closing line options

- "Every decision in the repo traces back to a specific piece of evidence in the EDA notebook, and
  the ones that are still open are written down as open."
- "The thing I would do next with more time is quantify the irreducible error floor directly, by
  simulating the same contamination on hold-out predictions."
