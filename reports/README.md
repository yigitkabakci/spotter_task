# reports/ — index

Nineteen documents. This index exists so a reviewer can find the one they want without opening all
of them.

**Start here:** [`final_report.md`](final_report.md) — the submission report. Everything else is the
evidence it cites.

---

## Submission

| file | what it is |
|---|---|
| [`final_report.md`](final_report.md) | The report. Problem, split, features, model selection, performance, error analysis, explainability, December, reproducibility, limitations |
| [`loom_script.md`](loom_script.md) | 2:30 walkthrough script with the files to have on screen |
| [`figures/december_chart.png`](figures/december_chart.png) | The required December chart, produced by `score.py` |

## Decision records — the reasoning behind the pipeline

| file | what it is |
|---|---|
| [`eda_to_engineering.md`](eda_to_engineering.md) | One-page handoff from analysis to engineering: confirmed, candidate and rejected decisions in a single table |
| [`feature_decision_log.md`](feature_decision_log.md) | Every feature decision with evidence and the condition that would reopen it. Entry **X1** is the `quote_signal` rejection |
| [`risk_register.md`](risk_register.md) | Ten risks, their status and what would change each rating |
| [`report_notes.md`](report_notes.md) | Findings N1–N27 as they emerged, each labelled pre-specified / amendment / descriptive / limitation |
| [`experiment_registry.md`](experiment_registry.md) | All eleven Milestone 5 experiments with acceptance criteria fixed **before** each ran |
| [`protocol_amendments.md`](protocol_amendments.md) | The two documented deviations, A1 and A2, with their triggers. There is no A3, and why |

## Experiment results

| file | experiment |
|---|---|
| [`model_comparison.md`](model_comparison.md) | **E0** — four candidate models across three folds |
| [`outlier_ablation.md`](outlier_ablation.md) | **E1 / E2** — outlier exclusion and robust loss |
| [`trend_ablation.md`](trend_ablation.md) | **E3 / E4** — trend as a feature, and detrend-and-reattach |
| [`nan_handling_ablation.md`](nan_handling_ablation.md) | **E5 / E6** — native NaN handling for the boosters |
| [`target_encoding_ablation.md`](target_encoding_ablation.md) | **E7a / E7b** — out-of-fold target encoding |
| [`smearing_ablation.md`](smearing_ablation.md) | **E8** — the retransformation correction, adopted |
| [`city_robustness.md`](city_robustness.md) | **E9** — unseen-city cold-start measurement |

## Analysis of the final model

| file | what it is |
|---|---|
| [`error_analysis.md`](error_analysis.md) | Where the error is: by segment, by month, the injected-noise population, calibration, log-residual spread |
| [`explainability.md`](explainability.md) | Feature importance, SHAP effects against the EDA's own measurements, and what shapes the December curve |
| [`test_coverage.md`](test_coverage.md) | Branch coverage on the submission path, and the gaps deliberately left open |

## Figures

| file | used in |
|---|---|
| [`figures/december_chart.png`](figures/december_chart.png) | The deliverable chart, from `score.py` |
| [`figures/error_by_segment.png`](figures/error_by_segment.png) | `error_analysis.md` A1 |
| [`figures/calibration_and_spread.png`](figures/calibration_and_spread.png) | `error_analysis.md` B1, B2 |
| [`figures/feature_importance.png`](figures/feature_importance.png) | `explainability.md` C1 |
| [`figures/dependence_curves.png`](figures/dependence_curves.png) | `explainability.md` C4 |
| [`figures/december_preview.png`](figures/december_preview.png) | `explainability.md` D1 — an internal plot of the same December predictions; the deliverable chart is `december_chart.png` |

---

## Reading paths

**"Show me the result."** `final_report.md` sections 5–7.

**"Is the evaluation sound?"** `final_report.md` section 2, then `protocol_amendments.md`, then the
limitations in section 11.

**"What was the hardest call?"** `feature_decision_log.md` entry X1, then `final_report.md` 3.3.

**"How were decisions actually made?"** `experiment_registry.md` — acceptance criteria were written
before results existed, and one near-miss (E6, 4.18% against a 5% bar) was rejected rather than have
the bar moved.

**"Can I reproduce it?"** The root `README.md` run block; `final_report.md` section 10 for the
three-run byte-identical verification.
