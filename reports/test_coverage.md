# Test coverage — Milestone 8

A verification round, not a coverage-chasing exercise. The suite was measured with branch coverage,
every gap was read rather than counted, and tests were added **only** where a decision point on the
**submission path** turned out to be untested. Branches that exist solely for the frozen Milestone 5
ablations are listed as known gaps and deliberately left uncovered.

```
pytest tests --cov=freight_rate --cov-branch --cov-report=term-missing
```

## Result

Baseline is the suite as it stood before this milestone, measured with `tests/test_guards.py`
excluded so the comparison is honest.

| module | line (before → after) | branch (before → after) |
|---|---|---|
| `evaluate.py` | 100% → **100%** | 100% → **100%** |
| `features.py` | 89.6% → **95.8%** | 77.5% → **92.5%** |
| `predict.py` | 61.8% → **97.1%** | 42.9% → **85.7%** |
| `validation.py` | 95.9% → **98.0%** | 91.7% → **100%** |
| `config.py` | 100% | 100% |
| `data.py` | 90.0% → **100%** | 50.0% → **100%** |
| `encoding.py` | 98.0% | 83.3% |
| `experiments.py` | 0% → 46.2% | 0% → 0% |
| `models.py` | 68.8% | 45.5% |
| **total** | 72.3% → **86.5%** | 65.3% → **76.6%** |

**118 tests, all passing** (baseline 103).

## What was untested, and now is

Fifteen tests in `tests/test_guards.py`. Each closes a measured gap on the submission path.

**The production training path had no coverage at all.** `train_final_model` and `save_artifact` —
the functions that produce the submission model — were never executed by the suite. The shared
fixture in `test_inference.py` reuses an artifact from disk when one exists, so coverage of that
path depended on whether someone had recently run `scripts/train.py`. Coverage that varies with
machine state is not coverage. There is now a test that trains, saves to a temporary path, reloads,
and predicts through both artifacts.

**Four `predict_dollars` and `load_artifact` guards.** A schema that does not match the trained
model, non-finite predictions, predictions that underflow to zero, and the "no trained model"
error that names `scripts/train.py`. Each is the difference between a clear failure and a corrupt
submission — `score.py` rejects any non-positive rate.

**Three December lookup invariants.** A city mapping to two coordinate pairs (the invariant the
December coordinate lookup depends on), a date that cannot be parsed, and a date with no non-null
`market_index`. The December path fails loudly rather than emitting a NaN that later gets imputed
away, and that is now tested rather than asserted in a docstring.

**Two configuration guards.** A nonsensical fold configuration (`n_folds` or `horizon_months`
below 1) and an unknown dataset name.

**One function from `experiments.py`.** `training_rows_after_exclusion` fits the power law that
defines the outlier threshold. Experiment E1 rejected outlier exclusion, and that rejection is only
trustworthy if the exclusion was fold-safe. The test confirms the kept rows are a subset of the
training slice, and that multiplying every validation target by 100 leaves the result unchanged.

## Known gaps, deliberately not filled

| # | location | what it is | why it stays |
|---|---|---|---|
| N1 | `predict.py:45`, `validation.py:42` | `__str__` methods | Display formatting. A test would assert the string, not behaviour |
| N2 | `predict.py:82` | `raise` if the target is non-positive before taking logs | Defensive. Unreachable without corrupting `train-test.csv`, whose minimum rate is \$57.22 |
| N3 | `predict.py:91->94` | the `smearing: false` branch | A config toggle, set to `true` since E8. The behaviour it guards is covered by `test_fit_predict_applies_smearing_only_when_asked` |
| N4 | `features.py` — `impute=False`, `city_encoding="target"`, `include_time_index=True` | the E5/E6, E7 and E3 ablation branches | **Not on the submission path.** They belong to frozen experiments; covering them would raise a percentage without protecting the deliverable. Three tests covering these were written and then removed for exactly this reason |
| N5 | `encoding.py:46->48, 82` | pre-supplied power-law coefficients; a length-mismatch raise | The coefficients argument exists for symmetry and is never called with a value; the raise is defensive |
| N6 | `experiments.py` (46% line, 0% branch) | ablation orchestration — the optional arms of `run_fold`, `_log_trend_offsets`, `results_table` | Analysis code for the **frozen** Milestone 5 experiments. Every arm was executed for real and its output recorded; tests added now could not change a recorded conclusion. The one function whose correctness materially backed a decision is tested (above) |
| N7 | `models.py` (68.8% line, 45.5% branch) | `make_model` branches for linear/forest/LightGBM, the robust objectives, LightGBM's categorical dtype alignment, the detrend offsets in `fit_predict` | Same reasoning as N6. The CatBoost path — the one that ships — is covered |
| N8 | `scripts/` | argument parsing, progress printing, report writing | Not part of the installed package and not measured. The logic they call is tested; the printing is not |

## Verdict

The submission path is covered at the branch level: training, the artifact lifecycle, both
prediction paths, the three December augmentation invariants, and the split configuration. Every
line still uncovered in `features.py`, `predict.py`, `evaluate.py` and `validation.py` is either
display code, a guard that cannot fire against the real data, or an ablation branch that does not
run in production.

What is *not* covered is the experiment machinery in `experiments.py` and `models.py`. That is a
real gap and should be read as one: those modules produced the Milestone 5 decisions, and their
correctness rests on the experiments having been run and their outputs inspected, not on tests. It
is recorded here rather than closed, because closing it now would consume effort without being able
to change a single frozen conclusion.
