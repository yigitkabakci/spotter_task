# Test coverage — Milestone 8

A verification round, not a coverage-chasing exercise. The suite was measured with branch
coverage, every gap was read rather than counted, and tests were added **only** where a real
decision point or error path turned out to be untested. Display code and CLI parsing are left
uncovered on purpose and listed below.

```
pytest tests --cov=freight_rate --cov-branch --cov-report=term-missing
```

## Result

| module | before | after | branch gaps remaining |
|---|---|---|---|
| `evaluate.py` | 100% | **100%** | none |
| `features.py` | 86% | **100%** | none |
| `validation.py` | 95% | **98%** | `__str__` only |
| `predict.py` | 59% | **95%** | see N2, N3 below |
| `config.py` | 100% | 100% | none |
| `data.py` | 83% | **100%** | none |
| `encoding.py` | 95% | 95% | see N4 |
| `experiments.py` | 0% | 41% | see N5 |
| `models.py` | 61% | 61% | see N6 |
| **total** | **71%** | **86%** | |

121 tests, all passing.

## What was actually untested, and now is

Eighteen tests were added in `tests/test_guards.py`. Each closes a measured gap:

**The production training path had no coverage at all.** `train_final_model` and `save_artifact` —
the functions that produce the submission model — were never executed by the suite. The shared
fixture in `test_inference.py` reuses an artifact from disk when one exists, so coverage of that
path depended on whether someone had run `scripts/train.py` recently. Coverage that varies with
machine state is not coverage. There is now a test that trains, saves to a temporary path, reloads
and predicts.

**Four `predict_dollars` guards.** Schema mismatch against the trained model, non-finite
predictions, predictions that underflow to zero, and the "no trained model" error naming
`scripts/train.py`. All are the difference between a clear failure and a corrupt submission.

**Six `make_preprocessor` branches.** The `impute=False` path used by the E5/E6 ablation, the
`city_encoding="target"` path used by E7, the `include_time_index=True` path used by E3, and the
three error paths guarding them. These are frozen experiment paths, but they are branches with
behaviour, not dead code.

**Three lookup invariants.** A city mapping to two coordinate pairs — the invariant the December
coordinate lookup depends on — plus the two date-parsing guards. The December path fails loudly
rather than emitting a NaN that later gets imputed away, and that is now tested rather than
asserted.

**One function from `experiments.py`.** `training_rows_after_exclusion` fits the power law that
defines the outlier threshold. Experiment E1 rejected outlier exclusion, and that rejection is only
trustworthy if the exclusion was fold-safe. The test confirms the returned rows are a subset of the
training slice and that corrupting every validation target leaves the result byte-identical.

## Known gaps, deliberately not filled

| # | location | what it is | why it stays |
|---|---|---|---|
| N1 | `predict.py:45`, `validation.py:42` | `__str__` methods | Display formatting. A test would assert the string, not the behaviour |
| N2 | `predict.py:82` | `raise` if the target is non-positive before taking logs | Defensive. Unreachable without corrupting `train-test.csv`, whose minimum rate is \$57.22 |
| N3 | `predict.py:91->94` | the `smearing: false` branch | A config toggle, set to `true` since E8. The behaviour it guards is already covered by `test_fit_predict_applies_smearing_only_when_asked` |
| N4 | `encoding.py:46->48, 82` | pre-supplied power-law coefficients; a length-mismatch raise | The coefficients argument exists for symmetry and is never used with a value; the raise is defensive |
| N5 | `experiments.py` (41%) | ablation orchestration — the optional arms of `run_fold`, `_log_trend_offsets`, `results_table` | Analysis code for the **frozen** Milestone 5 experiments. Every arm was executed for real and its output recorded; tests added now could not change a recorded conclusion. The one function whose correctness materially backed a decision is tested (above) |
| N6 | `models.py` (61%) | `make_model` branches for linear/forest/LightGBM, the robust objectives, LightGBM's categorical dtype alignment, the detrend offsets in `fit_predict` | Same reasoning as N5. The CatBoost path — the one that ships — is covered |
| N7 | `scripts/` | argument parsing, progress printing, report writing | Not part of the installed package and not measured. The logic they call is tested; the printing is not |

## The honest summary

The submission path — `features.py`, `predict.py`, `evaluate.py`, `validation.py`, `data.py`,
`config.py` — is at 95–100% with branch coverage, and every remaining line in it is either display
code or a guard that cannot fire against the real data.

What is *not* covered is the experiment machinery in `experiments.py` and `models.py`. That is a
real gap and should be read as one: those modules produced the Milestone 5 decisions, and their
correctness rests on the experiments having been run and their outputs inspected, not on tests.
It is recorded here rather than closed, because closing it now would consume effort without being
able to change a single frozen conclusion.
