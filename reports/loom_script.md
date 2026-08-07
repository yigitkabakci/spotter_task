# Loom script — 2:30

Distilled from `loom_notes.md`. Spoken lines, not bullet points to read aloud verbatim — say them
in your own words. Every number here is checked against its source report.

**No code walkthrough.** An evaluator can read the repository; what they cannot get from it in two
minutes is the reasoning chain. Show conclusions, not implementation.

---

## 0:00–0:20 · Framing

**On screen:** `README.md`, the "Validation strategy" table.

> "Predicting posted rate for freight loads. The modelling isn't the hard part — distance explains
> most of the variance. The interesting problems are structural, and there are three: the evaluation
> has to be time-ordered, one of the two market signals turns out to be unusable in exactly the
> period we're scored on, and about one and a half percent of the data is injected noise that
> dominates any squared-error metric.
>
> The split is rolling origin, three folds, a two-month horizon matching the two-month prediction
> window. Decisions are made on fold three."

---

## 0:20–0:55 · The finding to lead with

**On screen:** `reports/feature_decision_log.md`, entry X1 — the three-regime table.

> "`quote_signal` looked like a rate per mile — same scale, and multiplying it by distance
> reproduces the posted rate with a median error of fifty-six dollars. But the ratio was three times
> noisier than just using distance. Both readings were true, which meant I was averaging over two
> different things.
>
> Broken down by month: in January, February, March, June and September it reproduces the rate for
> ninety-three percent of loads. In April, May, July and October, for seven percent. The switches
> land exactly on month boundaries.
>
> Then the part that decided it. If it really is the rate per mile in those months, it has to carry
> the same structure the rate carries — the Reefer premium, the weight effect, the way rate per mile
> falls with distance. It does. And in the other four months every one of those signs is *flipped*.
>
> That test uses no target at all, only feature columns — so I could run it on the validation set.
> November and December come back completely flat. The whole prediction window is a third regime
> where the feature means nothing. So I dropped it."

**If there is a spare five seconds — the sharpest line in the project:**

> "Its PSI is 0.04. It's one of the most stable columns in the dataset. A standard drift dashboard
> would have waved it straight through — drift metrics compare distributions, not relationships."

---

## 0:55–1:20 · Data quality and the error floor

**On screen:** `reports/error_analysis.md`, section A3.

> "About one and a half percent of loads are injected noise — measured against what each load's own
> distance predicts, there's a tight band and then a gap with nothing in it.
>
> Those hundred and forty-four rows account for **ninety-seven and a half percent of the squared
> error**. And the fifty largest errors are *all* of them — not one genuine mispricing in the list.
> On everything else the model is at seventy-one dollars MAE instead of a hundred and twenty-seven.
>
> That's why RMSE separates the leading models by one percent while MAE separates them by eleven.
> RMSE here is mostly measuring noise no model could learn."

**Also worth mentioning if it flows:** two things that *looked* like data problems weren't — weights
over the legal payload are a generator clip, and extreme circuity is the seventy-mile distance floor
meeting approximate coordinates. Ruling things out is part of the job.

---

## 1:20–1:45 · Model selection

**On screen:** `reports/model_comparison.md`, the fold table.

> "Four models, identical preprocessing, three folds, no tuning — deliberately, so I wasn't
> comparing tuning effort instead of algorithm capacity. CatBoost wins on every fold and the gaps
> are twenty-plus standard errors.
>
> Eleven experiments in total, each changing exactly one thing, with acceptance criteria written
> down before each one ran. Two of them overturned my own prior recommendation. One near-miss —
> CatBoost's native missing-value handling came in at four point two percent against a five percent
> bar and I rejected it rather than move the bar.
>
> The final number is a hundred and twenty-seven dollars MAE on the fold-three hold-out. I don't
> quote a validation-set number anywhere, because validation.csv has no labels."

---

## 1:45–2:10 · Did the model learn the structure?

**On screen:** `reports/explainability.md`, section C3 — the six-row comparison.

> "The check I trust most. During exploratory analysis, before any model existed, I measured six
> effects directly from the data — the equipment premiums, the weight effect, the market index, the
> quarter-end lift, the spread across origin cities. The fitted model reproduces all six within
> six-tenths of a percentage point.
>
> One of them needed a correction, and the correction is the interesting part. Measured against the
> city column alone the model looked like it had learned nothing about cities. It had — through
> *latitude*. It prices a city by where it is, not by which city it is. That's why when I mask
> cities and force a cold start, the cost is at most one to two percent — which matters, because
> twelve percent of the rows I have to predict involve a city the model has never seen."

---

## 2:10–2:30 · December, and the honest limitation

**On screen:** `reports/figures/december_chart.png`.

> "The December chart fixes the route, equipment and weight, so everything you see is date effects.
> The week-to-week movement is the market index — it's the only input that varies across the
> thirty-one days. Quarter-end adds a constant one-point-four percent, and December is a quarter end.
>
> One limitation I'd rather state than bury: there's an upward drift in the data of about
> point-six percent a month that the market index doesn't explain. Tree models can't extrapolate a
> trend. I tested two corrections; both helped on the decisive fold and both blew up on another one,
> and a six-origin backtest showed extrapolating the trend is no better than assuming a flat level.
> So I left it uncorrected and wrote it down as a limitation rather than trading a known bias for an
> unbounded one."

---

## Closing options — pick one, five seconds

> "Every decision in the repo traces back to a specific piece of evidence, and the ones still open
> are written down as open."

> "The pipeline reproduces byte-for-byte across three clean runs, and the scorer accepts both output
> files."

---

## What to have open before recording

| order | file |
|---|---|
| 1 | `README.md` — validation strategy table |
| 2 | `reports/feature_decision_log.md` — entry X1 |
| 3 | `reports/error_analysis.md` — section A3 |
| 4 | `reports/model_comparison.md` — fold table |
| 5 | `reports/explainability.md` — section C3 |
| 6 | `reports/figures/december_chart.png` |

## Timing discipline

Segments 0:20–0:55 and 1:45–2:10 are the two that earn the video. If you run long, cut from 0:55–1:20
first (the data-quality section) and from the closing line — not from those two.
