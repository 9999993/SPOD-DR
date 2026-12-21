# Model card

## Model and use

SPOD-DR is a research model for five-grade diabetic retinopathy classification and referral from fundus images. The release includes five SPOD-DR backbones, classifier baselines, ablations and sensitivity variants. Use the [model index](../checkpoints/models.csv) and [download table](../README.md#model-downloads) to select an artifact. The repository is intended for research.

## Inputs and outputs

The inference entry uses preprocessed, ImageNet-normalized float32 RGB caches with shape `(3, 512, 512)`. It returns five grade probabilities, a grade prediction, a referral score and a decision using the corresponding fixed policy threshold. [Usage](USAGE.md#inference) describes preprocessing, weight downloads, model selection and output formats.

## Data and evaluation

The published [membership tables](../data/manifests/common/) describe 23,987 TRAIN images from EyePACS, APTOS and DeepDRiD Set A; 2,984 DEV images from the same sources; and 2,524 CAL images from EyePACS. DEV selects a checkpoint and CAL sets the referral threshold. DDR, IDRiD and MESSIDOR-2 are external evaluation cohorts. The released [results](RESULTS.md) give cohort sizes, metrics and uncertainty definitions. Dataset access and use are governed by the respective dataset terms.

## Release and reproducibility

The [v1.0.0 release](https://github.com/9999993/spod-dr/releases/tag/v1.0.0) provides weights, policies, prediction inputs and a provenance manifest. Baseline artifacts are listed in the [baseline documentation](NATIVE_BASELINES.md). For new baseline continuation, follow the [training guide](USAGE.md#classifier-baseline-training).

The reported confidence intervals quantify resampling uncertainty for fixed released models and thresholds. The [license](../LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES.md) describe reuse of code, checkpoints and included third-party materials.
