# Argus

Argus studies how reliably models detect insider threats in account activity (CERT r4.2) and attacks in network traffic (CICIDS2017 and CSE-CIC-IDS2018) under a false-alarm budget. A deterministic synthetic benchmark supports reproducible detector comparisons.

## Latest model comparison · December 2026

Step 16 compared random forests (RF), histogram gradient boosting (HGB) and logistic regression on previously studied development data. Each tree family used two minimum leaf sizes. All 15 fits used seed 42. Thresholds were fixed on calibration data before assessment. No candidate met all criteria for its direction.

| Assessment and model | Detected / positive | False alarms / limit | Change in detections and false alarms vs. control |
|---|---:|---:|---|
| CERT, fold 1 · RF32 | 181 / 222 account-days | 43 / 65 | +1 and +11 vs. historical S6 HGB |
| CICIDS2017, Thursday · HGB100 | 1,798 / 2,215 flows | 125 / 391 | −2 and −100 vs. historical HGB seed 7 |
| IDS2018, February 23 · HGB100 | 12 / 521 flows | 799 / 696 | +2 and −18 vs. HGB20 |
| IDS2018, February 28 · HGB100 | 134 / 43,515 flows | 764 / 343 | −36 and −53 vs. HGB20 |

CERT scenario 3 reached 8/32 days. CICIDS2017 reached 93.50% precision and 81.17% recall overall but missed all 35 Infiltration flows. On February 28, identical IDS2018 inputs with opposing labels cap any deterministic decision using these 76 fields at 10,964 detections (25.20%) within budget. The best retrospective ceiling among the five fitted rankings was 108. IDS2018 logistic regression reached its iteration limit before convergence.

[Comparison and reproduction instructions](docs/plan-fix-16.md) · [Metrics](docs/plan-fix-16/metrics.csv) · [Open quality issues](docs/quality-improvement-register.md) · [Q5 findings](docs/model-quality-q5.md) · [First-series manuscript](docs/plan-fix-15-manuscript.pdf)

## First model improvement series

Each candidate was compared with its own control on the same previously studied development records. The budget was at most one false alarm per 1,000 background records in each assessment day or fold.

| Dataset and change | Detections, control → candidate | False alarms, control → candidate | Decision |
|---|---:|---:|---|
| CERT r4.2 · revised HGB threshold calibration | 555 → 554 of 646 positive account-days | 118 → 105 | Advance to robustness testing. All three folds met both the budget and the 50% recall target, up from two. Scenario 3 remains at 8 of 32 days. |
| CICIDS2017 · HGB threshold calibrated on Wednesday background | 522 → 557 of 2,215 attack flows on Thursday (seed 42) | 62 → 64 | Partial gain. Seed 7 gained 77 detections and seed 21 gained none. The protocol required a gain on every seed. All three missed every Infiltration flow (35). |
| CSE-CIC-IDS2018 · additional RF feature measuring deviation from background | 52 → 35 of 44,036 attack flows across two February days | 581 → 433 | Reject this feature. Recall fell on both days. On February 28 the candidate detected only 34 of 43,515 attack flows. |

Independent confirmation remains open for all three datasets. Repeated seeds used the same assessment records. Only the CERT candidate qualified for further testing. [First-series decisions and evidence](docs/plan-fix-12-first-series-verdict.md) · [Preregistered criteria](docs/plan-fix-08-registration.md) · [Open model-quality issues](docs/quality-improvement-register.md)

## Earlier CERT r4.2 results

The S6 experiment tested two changes to histogram gradient boosting (HGB): comparing activity with the account's own recent history and weighting training days by group and class. Model selection used inner group splits. All three decision thresholds were fixed before outer assessment.

| Primary operating point | Precision | Recall | F1 | Mean fold PR-AUC | False alarms |
|---|---:|---:|---:|---:|---:|
| Historical HGB control | 52.23% | 59.91% | 0.5580 | 0.7056 | 354 |
| S6 selected models | 82.47% | 85.91% | 0.8415 | 0.8985 | 118 |

On 196,765 account-days, S6 detected **555 of 646 positive days**, up from 387. Two of three folds met the joint target of at least 50% recall and at most one false alarm per 1,000 background days. The third recorded 72 false alarms against a budget of 65. Scenario 3 remains difficult, with 8 of 32 positive days detected in a single incident-connected group.

These figures come from three previously used development folds with model seed 42. Independent confirmation remains open. The original CERT test was used on 2026-11-13. [Experiment report](docs/s6-factorial-experiment.md) · [Results for all 39 jobs](docs/s6-factorial-results.json)

## Project status

S3 delivered frozen inference and replay. S4 completed the baseline investigations and bounded model comparisons. S6.3 completed the personal-history and group-weight experiment. [S6.4 paired analysis](docs/s6-paired-assessment.md) and the [RF experiment](docs/s6-rf-experiment.md) are complete. The [Isolation Forest comparison](docs/s6-if-experiment.md) stopped after all nine internal pairs. Neither variant reached the operating target on any rotation.

The synthetic benchmark covers random forest, isolation forest and an LSTM autoencoder. Spectra Lab has a [local frozen run and profile viewer](docs/s5-frozen-overview.md). The [CICIDS2017 model comparison and frozen Friday evaluation](docs/s8-cicids2017-comparison.md) found low Friday recall for the Thursday-selected HGB. CSE-CIC-IDS2018 intake, development experiments and frozen evaluation are complete. [CSE-CIC-IDS2018 evaluation](docs/s8-cse-cic-ids2018-final.md) The published v0.2.0 release documents the historical synthetic reference.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Datasets and model weights are not included. Public sources require their own
acceptance manifests and local storage; see [dataset contracts](docs/datasets.md)
and [storage policy](docs/data-storage.md). `ARGUS_DATA_ROOT` must point to an
existing directory when configured.

## Isolated experiments

For new experiments, choose an **existing** artifact root. Every command
creates a separate UUID directory with checksummed inputs, state and results.

```bash
python3 src/experiment.py --root "$ARTIFACT_ROOT" prepare \
  --config configs/synthetic_v0.2.json
python3 src/experiment.py --root "$ARTIFACT_ROOT" candidate \
  --preparation "$PREPARATION" --model random_forest
# After configuration/threshold selection is frozen:
python3 src/experiment.py --root "$ARTIFACT_ROOT" final \
  --preparation "$PREPARATION" --candidate "$CANDIDATE"
```

Candidate reads train/validation; final evaluation is explicit. CERT development
preparations use separate assessment cohorts and prohibit real-test access.
Read the [isolated workflow](docs/isolated-experiments.md) and
[experimental protocol](docs/experimental-protocol.md) before launching research.

## Frozen runtime and scenario CLI

```bash
python3 src/argus.py --root "$ARTIFACT_ROOT" inspect --run "$CANDIDATE"
python3 src/argus.py --root "$ARTIFACT_ROOT" replay --run "$CANDIDATE"
python3 src/argus.py --root "$ARTIFACT_ROOT" replay \
  --run "$OPERATING_BUNDLE" --profile fp1_per_1000 \
  --source "$SAVED_ASSESSMENT" --role assessment
python3 src/argus.py --root "$ARTIFACT_ROOT" scenario \
  --run "$SYNTHETIC_CANDIDATE" --preparation "$SYNTHETIC_PREPARATION" \
  --position earlier --operation double
python3 src/argus.py --root "$ARTIFACT_ROOT" diagnose \
  --model-variants "$MODEL_VARIANTS_SERIES" \
  --operating-points "$OPERATING_POINT_SERIES"
```

Variables identify specific sealed artifacts. Operating bundles require an
explicit profile. Frozen inference preserves weights, feature order, window
membership, score policy, dtype and numeric thresholds; it performs no fit or
threshold selection.

Synthetic scenarios support raw `bytes_sent` at an endpoint or earlier window
member: no-op, double, zero or a finite nonnegative value. Full affected-user
history is recomputed through frozen state and checked against a separate
full-split oracle. Variant ground truth is unknown; variants never enter the
original benchmark metrics. CERT currently supports saved-input inspection
and replay; raw what-if needs a separate reaggregation contract.

See [inference](docs/s3-frozen-inference.md),
[diagnosis](docs/s3-frozen-diagnostics.md) and
[scenario protocol](docs/s3-synthetic-scenarios.md).

## Live experiment progress

```bash
python3 tools/cert_quality_progress.py --study "$QUALITY_STUDY" --cycle B
```

Open the printed localhost address in a Codex browser panel. The light observer
refreshes every four seconds: completed/failed/reused attempts, current model,
phase, session time and recent primary-profile metrics. Inner and outer checks
are labeled separately. It reads ledger metadata only, serves no dataset or
weights, and does not start training or change selection/budgets. Cycle A is
also supported. Active time is a wall-clock estimate; finalized time comes
from the recorded session. Missing executor evidence stays explicitly unfinished.

## Historical synthetic reference

The complete legacy reproduction command is:

```bash
./run_all.sh
python3 src/build_reference_snapshot.py
```

It trains/calibrates models, evaluates test and writes shared outputs. Use a
separate project copy for regression; new candidate studies use the isolated
workflow above.

The v0.2 reference has 30,000 events and 5,600 common test endpoints, including
361 anomalies, with a chronological 60/20/20 split and seed 42.

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 1.000 | 0.889 | 0.941 | 1.000 |
| Isolation Forest | 0.393 | 0.496 | 0.439 | 0.403 |
| LSTM Autoencoder | 0.443 | 0.399 | 0.420 | 0.351 |

These synthetic families are strongly separable, especially for RF. The table
is an engineering reference and must not be compared with CERT as a shared
quality scale. The compact [reference snapshot](results/baseline_reference/)
remains unchanged.

## Verification

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests
bash -n run_all.sh
git diff --check
```

S3 acceptance passed 104 tests, 30 synthetic scenario checks and exact saved
CERT replay. Full legacy regression in a temporary copy preserved RF/IF/LSTM
metrics. Source data, checkpoints, thresholds and state remain authoritative.

## Project scope and documentation

Argus is a research prototype. Spectra Lab is the local research workspace. Its run overview links false alarms and missed detections to [saved window-level decisions](docs/s5-frozen-errors.md). EventLens is its historical investigation name. Live collection and production SIEM integration are outside the current implementation.

- [Permanent repository rules](AGENTS.md) and [contributing](CONTRIBUTING.md)
- [Comprehensive S1–S4 report and remaining work](docs/s1-s4-comprehensive-report.md)
- [Architecture](docs/architecture.md), [roadmap](docs/roadmap.md)
- [Completed S4 quality plan](docs/s4-model-quality-plan.md)
- [S4 quality synthesis and fixed-case review](docs/s4-quality-synthesis.md)
- [S6 personal-context protocol](docs/s6-personal-context-plan.md)
- [Dataset research](docs/datasets.md), [feature contracts](docs/features.md)
- [Spectra implementation plan](docs/spectra-lab-implementation-plan.md)
- [Design requirements](docs/design.md), [literature](docs/literature-review.md)

Git contains code, tests, configs, protocols, compact research results and the synthetic
reference. Downloaded data, weights, full predictions, experiment directories,
local reports, presentations and design previews stay outside version control.

Argus code is licensed under [MIT](LICENSE). Dataset terms are separate.
