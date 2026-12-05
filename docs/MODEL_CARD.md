# Model card

## Model and use

SPOD-DR is a research model for five-grade diabetic retinopathy classification and referral from fundus images. The release includes five SPOD-DR backbones, classifier baselines, ablations and sensitivity variants. Use the [model index](../checkpoints/models.csv) and [download table](../README.md#model-downloads) to select an artifact. Performance in other populations, devices and deployment settings has not been established by the published evaluations; the repository is intended for research rather than autonomous clinical decisions.

## Inputs and outputs

The inference entry uses preprocessed, ImageNet-normalized float32 RGB caches with shape `(3, 512, 512)`. It returns five grade probabilities, a grade prediction, a referral score and a decision using the corresponding fixed policy threshold. [Usage](USAGE.md#inference) describes preprocessing, weight downloads, model selection and output formats.

## Data and evaluation

The published [membership tables](../data/manifests/common/) describe 23,987 TRAIN images from EyePACS, APTOS and DeepDRiD Set A; 2,984 DEV images from the same sources; and 2,524 CAL images from EyePACS. DEV selects a checkpoint and CAL sets the referral threshold. DDR, IDRiD and MESSIDOR-2 are external evaluation cohorts. The released [results](RESULTS.md) give cohort sizes, metrics and uncertainty definitions. Dataset access and use are governed by the respective dataset terms.

The public tables support exact source and image-ID overlap checks. They do not by themselves establish that related patients, renamed copies or near-duplicate images are absent across all sources.

## Provenance and reproducibility

The [v1.0.0 release](https://github.com/9999993/SPOD-DR/releases/tag/v1.0.0) provides weights, policies, prediction inputs and a corrected provenance manifest. The current source is on [main](https://github.com/9999993/SPOD-DR/tree/main); the tag and original artifact source commits are identified separately in the release notes.

The recorded configuration hashes for the five historical classifier baselines differ from the previously supplied configurations, now removed as separate files; the original matching configuration files have not been recovered. See [baseline provenance](NATIVE_BASELINES.md#historical-configuration-provenance). This does not prevent inference using the released weights and policies, but it limits independent verification of the exact historical training settings. New baseline continuation requires a parent checkpoint with matching dataset identity; see [training usage](USAGE.md#classifier-baseline-training).

The reported confidence intervals quantify resampling uncertainty for fixed released models and thresholds; they do not measure variability across independent retraining seeds. The [license](../LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES.md) describe reuse of code, checkpoints and included third-party materials.
