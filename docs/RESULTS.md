# Experimental results

Results across DDR, IDRiD, and MESSIDOR-2. [Back to the repository](../README.md).

QWK measures ordinal grading agreement; AUROC measures referral discrimination. FPR is the false-positive rate among reference grades 0–1; FNR is the false-negative rate among reference grades 2–4. Rate fields in the model-linked result tables use the 0–1 scale; rate differences labeled `pp` use percentage points. The source workbook tables use percentages for rates.

The [numerical workbook](assets/spod-dr/manuscript-tables.xlsx) includes the five-backbone means and paired intervals. See the tables below for the model-linked results, component ablations, sensitivity analyses, referral errors, training records, and confidence intervals.

## Ablation studies

[Complete five-backbone ablation results](../results/ablation.csv) · [Original component ablation table](assets/spod-dr/experiment-data/ablation.csv)

FULL, NO_DESTYLE, NO_LOCAL, and NO_SAM cover five backbones and three cohorts (60 rows). Each configuration has its own selected checkpoint and CAL threshold. NO_LOCAL removes the local branch, its auxiliary supervision, and local–global fusion.

Three additional settings examine the mean-consistency and fusion components: `NO_CROSS_VIEW_MEAN_CONSISTENCY` removes cross-view mean consistency; `NO_MEAN_CONSISTENCY_SOFTMAX_AVERAGE` removes the same consistency term and averages the two branches' softmax outputs; `NO_BRANCH_MEAN_DISAGREEMENT` removes the branch-mean disagreement term from the fused variance.

Download the corresponding model archive from [Model downloads](../README.md#model-downloads), extract `checkpoints/` into the repository root, and select the backbone and variant in the existing inference entry:

```bash
python src/scripts/release_predict.py --family ablation --backbone B0 --variant NO_CROSS_VIEW_MEAN_CONSISTENCY --inputs local-data/inputs.json --output runs/ablation-predictions --device cpu
```

[Settings and source identifiers](../results/readout_settings.csv) · [Selected steps and EyePACS thresholds](../results/ablation_selection.csv) · [Comparison of the two readouts without mean consistency](../results/readout_comparison.csv). The source commit for the additional settings is `397c91f33ae6b2a113bd33417eab4b86aeb3db40`.

[Forward comparison](../results/readout_forward_equivalence.csv) records all 15 selected checkpoints. The original and released inference paths used the same preprocessed input and checkpoint on CPU, with strict state loading, evaluation mode and phase 0. Absolute tolerances were 1e-6 for log probabilities and referral log-odds and 1e-7 for probabilities.

In the result table, `delta_qwk_vs_full` and `delta_auroc_vs_full` are the configuration minus the same-backbone FULL model; `delta_fpr_pp_vs_full` and `delta_fnr_pp_vs_full` use the same direction in percentage points. The readout comparison subtracts the Gaussian readout setting from the softmax-average setting. `grading_nll` and `grading_brier` are five-class grading metrics; `grading_ece_15bin` uses maximum class confidence and 15 equal-width bins. The readout comparison's `delta_nll`, `delta_brier`, and `delta_ece` use these grading metrics. The existing `nll` field is five-class grading NLL; `brier` and `ece` report binary referral metrics, with `ece` using 10 equal-width bins.


## Result tables

| File | Rows | Contents |
|---|---:|---|
| [main.csv](../results/main.csv) | 15 | Five main models across three cohorts |
| [ablation.csv](../results/ablation.csv) | 105 | FULL and six ablations across five backbones and three cohorts |
| [sensitivity.csv](../results/sensitivity.csv) | 135 | K and rho settings for five backbones |
| [native.csv](../results/native.csv) | 15 | Five classifier baselines across three cohorts |

For released models, `release_artifact_id` connects rows to the [model index](../checkpoints/models.csv). FULL/default rows reuse main-model results.

## Referral threshold fields

`threshold` in POLICY.json and `logodds_threshold` in the threshold table specify the referral cutoff on the log-odds score scale. `risk_probability` and `probability_threshold` express that cutoff as `sigmoid(threshold)`.

## Metrics

| Field | Meaning and units |
|---|---|
| images | DDR 12,422; IDRiD 103; MESSIDOR-2 1,744 |
| positive / negative | Grades 2–4 / grades 0–1 |
| qwk / auroc | Dimensionless |
| false_referral_grade01 / FR_* | False referrals among grades 0–1 |
| miss_grade234 / MISS_* | Missed referrals among grades 2–4 |
| *_numerator / *_denominator | Event count / applicable population size |
| estimate / ci95_low / ci95_high | Estimate and 95% interval; event rates use the 0–1 scale |
| delta_pp / ci95_*_pp | Percentage points |
| units / resampling_unit | Images for DDR/IDRiD; official examination groups for MESSIDOR-2 |

Grade-specific rates use the corresponding grade as their denominator. Blank optional fields indicate unavailable values.

## Confidence intervals

| Table | Rows | Comparison |
|---|---:|---|
| [ci/native_absolute.csv](../results/ci/native_absolute.csv) | 60 | Absolute metrics for the five classifier baselines |
| [ci/swin_absolute.csv](../results/ci/swin_absolute.csv) | 48 | Absolute metrics for Swin-Tiny FULL and its three ablations |
| [ci/main_vs_native.csv](../results/ci/main_vs_native.csv) | 60 | SPOD-DR minus the same-backbone classifier baseline |
| [ci/swin_ablation_paired.csv](../results/ci/swin_ablation_paired.csv) | 36 | Each Swin-Tiny ablation minus FULL |

For main-minus-baseline differences, positive QWK/AUROC and negative FPR/FNR favor SPOD-DR. For ablation-minus-FULL differences, the same signs favor the ablation. Model identifiers and `release_artifact_id` identify the compared checkpoints.

Bootstrap intervals use 10,000 non-stratified draws (seed 20261016), shared resampling for paired differences, and percentile limits. DDR and IDRiD use image-level resampling; MESSIDOR-2 uses 874 official examination groups (870 pairs and four singletons). Model weights and CAL thresholds remain fixed; intervals are unadjusted for multiple comparisons.

For zero-event absolute missed-referral rates on IDRiD (0/64), the absolute metrics table uses a two-sided Clopper–Pearson exact binomial interval of 0–5.60%. Paired differences use bootstrap intervals throughout.

ORDER-DR is adapted from the authors’ code under the shared evaluation protocol, using seed 2101, two equally weighted B0 members, and a fixed UNIFIED_CAL threshold. The paired-differences CSV gives SPOD-DR B0 minus ORDER-DR as a separate comparison. The absolute-metrics CSV includes ORDER-DR results. See the [CI commands](USAGE.md#confidence-intervals) for saved predictions and interval calculation.

## Result sources and workbook tabs

| CSV | Workbook tab | Rows | Contents |
|---|---|---:|---|
| [main.csv](assets/spod-dr/experiment-data/main.csv) | `Main_results` | 30 | Five same-backbone comparisons across three cohorts |
| [ablation.csv](assets/spod-dr/experiment-data/ablation.csv) | `Ablation` | 60 | FULL and three component ablations for all five backbones |
| [sensitivity-rho.csv](assets/spod-dr/experiment-data/sensitivity-rho.csv) | `SAM_radius` | 75 | Five SAM radius settings for five backbones |
| [sensitivity-k.csv](assets/spod-dr/experiment-data/sensitivity-k.csv) | `Query_count` | 75 | Five query counts for five backbones |
| [absolute_metrics_ci.csv](assets/spod-dr/experiment-data/absolute_metrics_ci.csv) | `Absolute_metrics` | 132 | Absolute metrics, 95% CIs, and available event counts |
| [paired-differences.csv](assets/spod-dr/experiment-data/paired-differences.csv) | `Paired_differences` | 72 | Paired differences and 95% CIs, including ORDER-DR comparisons |
| [grade-counts.csv](assets/spod-dr/experiment-data/grade-counts.csv) | `Grade_counts` | 90 | Missed referrals and denominators for grades 2–4; the workbook also includes false positives for grades 0–1 |
| [training-summary.csv](assets/spod-dr/experiment-data/training-summary.csv) | `Training_summary` | 15 | First/last recorded losses for each backbone and training phase |
| [validation.csv](assets/spod-dr/experiment-data/validation.csv) | `DEV_records` | 25 | DEV selection records |
| [thresholds.csv](assets/spod-dr/experiment-data/thresholds.csv) | `Thresholds` | 5 | Selected main-model steps and fixed referral thresholds |
| [calibration.csv](assets/spod-dr/experiment-data/calibration.csv) | `Calibration` | 10 | Main-model and baseline CAL sensitivity records |
| [S15a.csv](assets/spod-dr/experiment-data/S15a.csv) | `S15a` | 75 | Referral-negative and referral-positive image counts by predicted grade |
| [S15b.csv](assets/spod-dr/experiment-data/S15b.csv) | `S15b` | 5 | Reference grades among referral-positive images predicted as grade 0 or 1 by B3 on MESSIDOR-2 |
| [referral-errors-by-grade.csv](assets/spod-dr/experiment-data/referral-errors-by-grade.csv) | `Grade_counts` | 150 | False-positive and false-negative counts by reference grade |
| [ablation.csv](../results/ablation.csv) | `Readout_ablation` | 45 | Three readout and fusion settings across five backbones and three cohorts |
| [ablation_selection.csv](../results/ablation_selection.csv) | `Readout_thresholds` | 15 | Selected steps and threshold-selection outcomes for the readout and fusion settings |

QWK and AUROC are unitless. The source tables label error rates as percentages and their differences as percentage points. In the v1.0.0 workbook, `Backbone_means` reports AUROC on the 0–1 scale. Paired differences and confidence intervals use the same units.

The [reproduction command](USAGE.md#grading-outputs-and-referral-decisions) generates the cross-tabulations and reference-grade error counts from the saved predictions and fixed CAL thresholds.
