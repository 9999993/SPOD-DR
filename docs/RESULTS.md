# Experimental results

Results across DDR, IDRiD, and MESSIDOR-2, with vector figures and aggregate source tables. [Back to the repository](../README.md).

## Reading the figures

QWK measures ordinal grading agreement; AUROC measures referral discrimination. FPR is the false-positive rate among reference grades 0–1; FNR is the false-negative rate among reference grades 2–4. Rates are percentages and rate differences are percentage points (pp).

Figure labels use B0/B3 for EfficientNet-B0/B3, ConvNeXt for ConvNeXt-Tiny, and Swin for Swin-Tiny.

## Manuscript Figure 2

[Figure 2. Lesion overlap in DDR fundus photographs (PDF)](assets/spod-dr/figure-2.pdf). In each example, the baseline misclassified the image and SPOD-DR assigned the reference grade. The heading gives the reference grade, and each panel shows the model’s prediction. Lesion annotations are from DDR. White marks annotated lesion pixels in the top 10% of Grad-CAM responses for the reference grade within the visible fundus. Red marks annotated lesion pixels outside that region.

## Main results

![Heatmap of SPOD-DR minus same-backbone baseline for QWK, AUROC, false-referral rate, and missed-referral rate](assets/spod-dr/experiments/main-results.png)

Each entry is SPOD-DR minus its same-backbone baseline (manuscript Tables 3 and 4). Blue indicates a favorable change. Brown indicates an unfavorable change. Color intensity is scaled within each metric. The paired intervals are available in the source table below.

[Vector figure](assets/spod-dr/experiments/main-results.svg) · [Main values, Tables 3 and 4](assets/spod-dr/experiment-data/main.csv) · [Absolute results and 95% CIs](assets/spod-dr/experiment-data/absolute_metrics_ci.csv) · [Paired differences and 95% CIs](assets/spod-dr/experiment-data/paired-differences.csv)

## Ablation studies

[Complete five-backbone ablation table](assets/spod-dr/experiment-data/ablation.csv)

FULL, NO_DESTYLE, NO_LOCAL, and NO_SAM cover five backbones and three cohorts (60 rows). Each configuration has its own selected checkpoint and CAL threshold. NO_LOCAL removes the local branch, its auxiliary supervision, and local–global fusion.

## Referral errors by reference grade (Table 6)

[All five grades (CSV)](assets/spod-dr/experiment-data/referral-errors-by-grade.csv) · [Numerical workbook, including five-backbone means and paired intervals](assets/spod-dr/manuscript-tables.xlsx)

Rows give false positives for reference grades 0 and 1 and false negatives for grades 2–4. Percentages use the number of images of the corresponding reference grade. On MESSIDOR-2, all five backbones produced fewer false positives in both grades 0 and 1. On DDR, all five missed fewer grade 4 images, but had more false positives in grade 1.

### Missed referrals (grades 2–4)

![Horizontal dumbbell plots compare baseline open circles and SPOD-DR filled squares for grades 2, 3, and 4 in each cohort](assets/spod-dr/experiments/grade_comparison.png)

Baseline is an open circle; SPOD-DR is a filled square. Leftward shifts mean fewer missed referrals. All grades share a horizontal scale within each cohort; scales differ between cohorts. Denominators for grades 2/3/4 are 4,477/236/913 (DDR), 32/19/13 (IDRiD), and 347/75/35 (MESSIDOR-2). PDR misses decreased across all five backbones on DDR; on MESSIDOR-2, they increased from 0/35 to 1/35 for EfficientNet-B0 and ResNet-50.

[Vector figure](assets/spod-dr/experiments/grade_comparison.svg) · [Missed referrals by grade](assets/spod-dr/experiment-data/grade-counts.csv)

## SAM perturbation radius

![False-referral and missed-referral rates across five SAM radius settings for five backbones and three datasets](assets/spod-dr/experiments/rho_response.png)

Rho is the SAM training perturbation radius. Five backbones are shown with K fixed at 6. The horizontal axis uses a log2 scale; the dashed line marks the default rho of 0.025. Lines connect the point estimates for each configuration.

[Vector figure](assets/spod-dr/experiments/rho_response.svg) · [Results by SAM radius](assets/spod-dr/experiment-data/sensitivity-rho.csv)

## Query-count trade-offs

Each point is a K setting at rho = 0.025. The axes show FPR and FNR; lower is better on both. Labels give K, and filled symbols mark K = 6.

### DDR

![DDR false-referral versus missed-referral rates for K of 2, 4, 6, 8, and 10 across five backbones](assets/spod-dr/experiments/K_DDR.png)

[Vector figure](assets/spod-dr/experiments/K_DDR.svg)

### IDRiD

![IDRiD false-referral and missed-referral rates across query counts and backbones](assets/spod-dr/experiments/K_IDRiD.png)

[Vector figure](assets/spod-dr/experiments/K_IDRiD.svg)

### MESSIDOR-2

![MESSIDOR-2 false-referral versus missed-referral rates showing the trade-offs across query counts and backbones](assets/spod-dr/experiments/K_MESSIDOR-2.png)

[Vector figure](assets/spod-dr/experiments/K_MESSIDOR-2.svg) · [Results by query count](assets/spod-dr/experiment-data/sensitivity-k.csv)

## Training curves

![Unsmoothed training-batch losses for five backbones, with phase boundaries and the selected B3 checkpoint marked; loss ranges differ between panels](assets/spod-dr/experiments/training-loss.png)

P, O1, and O2 denote base training, readout adaptation, and joint optimization. Phase boundaries are 15,001 and 16,501; B3 selects step 18,001. Each panel uses its own loss scale. The training summary gives the first and last recorded losses for each phase.

[Vector figure](assets/spod-dr/experiments/training-loss.svg) · [Training summary](assets/spod-dr/experiment-data/training-summary.csv) · [DEV records](assets/spod-dr/experiment-data/validation.csv) · [Selected checkpoints and thresholds](assets/spod-dr/experiment-data/thresholds.csv) · [CAL results](assets/spod-dr/experiment-data/calibration.csv)

## Result tables

| File | Rows | Contents |
|---|---:|---|
| [main.csv](../results/main.csv) | 15 | Five main models across three cohorts |
| [ablation.csv](../results/ablation.csv) | 60 | FULL and three ablations for five backbones |
| [sensitivity.csv](../results/sensitivity.csv) | 135 | K and rho settings for five backbones |
| [native.csv](../results/native.csv) | 15 | Five classifier baselines across three cohorts |

`release_artifact_id` connects these rows to the [model index](../checkpoints/models.csv). FULL/default rows reuse main-model results.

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
| [grade-counts.csv](assets/spod-dr/experiment-data/grade-counts.csv) | `Grade_counts` | 90 | Missed referrals and denominators for grades 2–4 |
| [training-summary.csv](assets/spod-dr/experiment-data/training-summary.csv) | `Training_summary` | 15 | First/last recorded losses for each backbone and training phase |
| [validation.csv](assets/spod-dr/experiment-data/validation.csv) | `DEV_records` | 25 | DEV selection records |
| [thresholds.csv](assets/spod-dr/experiment-data/thresholds.csv) | `Thresholds` | 5 | Selected main-model steps and fixed referral thresholds |
| [calibration.csv](assets/spod-dr/experiment-data/calibration.csv) | `Calibration` | 10 | Main-model and baseline CAL sensitivity records |
| [S15a.csv](assets/spod-dr/experiment-data/S15a.csv) | `S15a` | 75 | Referral-negative and referral-positive image counts by predicted grade |
| [S15b.csv](assets/spod-dr/experiment-data/S15b.csv) | `S15b` | 5 | Reference grades among referral-positive images predicted as grade 0 or 1 by B3 on MESSIDOR-2 |

| [referral-errors-by-grade.csv](assets/spod-dr/experiment-data/referral-errors-by-grade.csv) | `Referral_errors_by_grade` | 150 | False-positive and false-negative counts by reference grade |

QWK and AUROC are unitless. The source tables label error rates as percentages and their differences as percentage points. The `Backbone_means` worksheet uses AUROC multiplied by 100. Divide its AUROC values, differences, and interval endpoints by 100 to report them on the manuscript's 0–1 scale.

The [reproduction command](USAGE.md#grading-outputs-and-referral-decisions) generates the cross-tabulations and reference-grade error counts from the saved predictions and fixed CAL thresholds.

