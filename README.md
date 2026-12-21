<img alt="SPOD-DR" src="docs/assets/spod-dr/readme-hero.png" width="100%">

# SPOD-DR

SPOD-DR combines local and global severity distributions for five-grade diabetic retinopathy classification and referral.

[Quick start](#quick-start) · [Models](#model-downloads) · [Usage and training](docs/USAGE.md) · [Results](docs/RESULTS.md) · [Model card](docs/MODEL_CARD.md)

## Method overview

[![SPOD-DR framework and joint optimization](docs/assets/spod-dr/method-overview.png)](docs/assets/spod-dr/method-overview.svg)

Local query aggregation and global pooling produce two severity distributions. Inverse-variance fusion accounts for branch disagreement; ordinal integration yields grade probabilities and a referral score. The lower panel shows auxiliary supervision and joint optimization with SAM; xγ denotes the gamma-transformed input. Intermediate representations are schematic.

[Vector figure](docs/assets/spod-dr/method-overview.svg).

## Experiments

Five backbones: EfficientNet-B0, EfficientNet-B3, ConvNeXt-Tiny, ResNet-50, and Swin-Tiny.

| Experiment | Checkpoints | Results |
|---|---:|---|
| SPOD-DR | 5 | [main.csv](results/main.csv) |
| Ablation studies | 30 | [ablation.csv](results/ablation.csv) |
| Sensitivity analysis (K and rho) | 40 | [sensitivity.csv](results/sensitivity.csv) |
| Standard classifier baselines | 5 | [native.csv](results/native.csv) |

All experiments cover the five backbones. The default is `K=6, rho=0.025`.

[Results and metric definitions](docs/RESULTS.md)

## Quick start

The model and prediction release is [v1.0.0](https://github.com/9999993/spod-dr/releases/tag/v1.0.0). The [release manifest](https://github.com/9999993/spod-dr/releases/download/v1.0.0/manifest-v1.0.0.json?v=restore20261209) records release provenance and SHA-256 hashes; verify it with [manifest-v1.0.0.sha256](https://github.com/9999993/spod-dr/releases/download/v1.0.0/manifest-v1.0.0.sha256?v=restore20261209). SHA-256 values for the additional ablation models are in [models-component-ablation.sha256](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-component-ablation.sha256).

Download the [v1.0.0 source snapshot (ZIP)](https://github.com/9999993/spod-dr/archive/refs/tags/v1.0.0.zip) and run the commands below from the extracted directory.

On Windows, extract or clone into a short path such as `C:\src\SPOD-DR`. This keeps the bundled source paths within the Windows path limit.

Use Python 3.11. First install a compatible PyTorch/torchvision pair using the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install the remaining dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

1. Download [models-main.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-main.zip) for the example below and extract its `checkpoints/` directory into the repository root.
2. Follow the [preprocessing and input-manifest guide](docs/USAGE.md#input-manifest) to prepare `local-data/inputs.json`. Inputs are ImageNet-normalized float32 caches of shape `(3, 512, 512)`.
3. Run inference with a new output directory:

```bash
python src/scripts/release_predict.py --family main --backbone SwinTiny --inputs local-data/inputs.json --output runs/swin-predictions --device cuda --batch-size 1
```

Use `--device cpu` for CPU inference. Select the released model directly with `--family main` or `--family native` and `--backbone B0`, `B3`, `ConvNeXtTiny`, `ResNet50`, or `SwinTiny`. For a native baseline, extract `models-baseline.zip` first. Inference uses the registered weight and POLICY and does not require the native training configuration files. Outputs include grade predictions and referral decisions using the model's fixed threshold. See the [usage guide](docs/USAGE.md) for other model families, training, and confidence intervals.

## Model downloads

| Archive | Contents |
|---|---|
| [models-main.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-main.zip) | 5 main models and their policies |
| [models-ablation.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-ablation.zip) | 15 ablation models and their policies |
| [models-no-cross-view-mean-consistency.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-no-cross-view-mean-consistency.zip) | Without cross-view mean consistency: five backbones and policies |
| [models-no-mean-consistency-softmax-average.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-no-mean-consistency-softmax-average.zip) | Without mean consistency and with two-branch softmax averaging: five backbones and policies |
| [models-no-branch-mean-disagreement.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-no-branch-mean-disagreement.zip) | Without branch-mean disagreement: five backbones and policies |
| [models-sensitivity-k.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-sensitivity-k.zip) | 20 query-count sensitivity models across all five backbones, with policies |
| [models-sensitivity-rho.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-sensitivity-rho.zip) | 20 rho sensitivity models across all five backbones, with policies |
| [models-baseline.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-baseline.zip) | 5 standard classifier baselines and policies; see [baseline documentation](docs/NATIVE_BASELINES.md) |
| [models-baseline-parents.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/models-baseline-parents.zip) | 5 historical parent checkpoints; see the training guide for new continuation |

The [model index](checkpoints/models.csv) maps each final weight to its POLICY and results; native training settings are built into the code. To build a parent checkpoint, use the [baseline base-training entry](docs/USAGE.md#classifier-baseline-training) with [public initialization](docs/USAGE.md#public-initialization).

Saved predictions for confidence intervals: [ci-inputs.zip](https://github.com/9999993/spod-dr/releases/download/v1.0.0/ci-inputs.zip). Extract its `local-data/ci/` directory into the repository root and follow the [CI commands](docs/USAGE.md#confidence-intervals).

The [paper numerical workbook](docs/assets/spod-dr/manuscript-tables.xlsx) includes the five-backbone summary, reference-grade event counts, and readout-ablation results and thresholds. [Grade-specific counts (CSV)](docs/assets/spod-dr/experiment-data/referral-errors-by-grade.csv) · [Workbook SHA-256](docs/assets/spod-dr/manuscript-tables.sha256).

The [supplementary methods and results](https://github.com/9999993/spod-dr/releases/download/v1.0.0/ESM_1.pdf) (Online Resource 1) and [numerical workbook](https://github.com/9999993/spod-dr/releases/download/v1.0.0/ESM_2.xlsx) (Online Resource 2) are available in [v1.0.0](https://github.com/9999993/spod-dr/releases/tag/v1.0.0), together with the model weights and prediction files. [SHA-256 checksums](https://github.com/9999993/spod-dr/releases/download/v1.0.0/paper-materials.sha256) cover both supplementary files.

## Repository layout

| Directory | Contents |
|---|---|
| `src/scripts/` | Model, training, selection, calibration, and inference code |
| `configs/` | Experiment settings and example data configuration |
| `checkpoints/` | Model index, policies, and extracted weights |
| `data/` | Preprocessing code and study membership tables |
| `results/` | Model-linked result tables and confidence intervals |
| `docs/` | Usage guide, result tables, and metric definitions |
| `reproduce/ci/` | Confidence intervals from saved predictions |
| `tests/` | Interface and implementation tests |

## Data and evaluation

| Split | Images | Purpose |
|---|---:|---|
| TRAIN | 23,987 | Fit model weights |
| DEV | 2,984 | Select a checkpoint |
| CAL | 2,524 | Set the referral threshold |

Each configuration has its own selected checkpoint and CAL-fitted threshold. CAL selects the highest threshold whose one-sided 90% Wilson lower bound for sensitivity is at least 0.90.

All released model families share the [same study splits](data/manifests/model_splits.csv). Weights and thresholds are then fixed for evaluation on **DDR (12,422 images), IDRiD (103), and MESSIDOR-2 (1,744)**, excluded from TRAIN, DEV, and CAL.

Use the [data preparation guide](docs/USAGE.md#data-preparation) to obtain dataset images and prepare local inputs.

## License

Code, documentation, and released SPOD-DR checkpoints use the [MIT License](LICENSE). Third-party material retains the licenses described in [Third-party notices](THIRD_PARTY_NOTICES.md).
