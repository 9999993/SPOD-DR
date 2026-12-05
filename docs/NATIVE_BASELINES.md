# Classifier baselines

## Shared protocol
The documented protocol uses TRAIN for parameter updates, DEV for checkpoint selection, and CAL for referral-threshold selection; external datasets are used for evaluation. It covers EfficientNet-B0/B3, ConvNeXt-Tiny, ResNet-50, and Swin-Tiny. The current base-training configuration uses FP64 log-softmax NLL for B0 and ConvNeXt-Tiny, and FP32 cross-entropy for B3, ResNet-50, and Swin-Tiny.

## Artifact mapping
The documented schedule comprises 15,001 base-training updates followed by 1,500 classifier-head adaptation and 4,500 joint-training updates. Each backbone has a designated base checkpoint, selected continuation checkpoint, and fixed referral policy. See [native_baseline_lineage.csv](native_baseline_lineage.csv) for the artifact records. The selected step is 21,001 for B0 and 18,001 for the other four backbones.

## Historical configuration provenance
Each of the five released baseline checkpoints contains a `config_sha256` value that differs from the SHA-256 of its corresponding published `configs/native/<backbone>.json` file. The published files in the original release source commit and current branch have the same hashes. No exact matching file was found among files up to 5 MB in either source tree. Without the original files, these differences cannot be classified as formatting-only or as changes to training settings. The public configuration is therefore not independently verified as the exact configuration associated with each historical checkpoint.

| Backbone | SHA-256 recorded in checkpoint | SHA-256 of published native configuration |
|---|---|---|
| B0 | `c7bca1683e26fd1e1eec4616f7cec60bfef593770df08bd7d4844e8078100aa6` | `2f3ac44003eaa659452b42c01113ff4984d76688d793f7c4c70067b978342b4a` |
| B3 | `97c64c3ce741306f83e8700df77388bf4a91e243b6f050c93573477b57ac80d2` | `b1a47d1908f5f45039bb25b7503efa693b3d1058c974870e605e0092e6d5b920` |
| ConvNeXtTiny | `452a918f479ac35ef68ab42c4c5bad58ff24b81dd229c8110612cd6d622c1c37` | `7f5c4d992181def72b75310789b3810b85f3318520aab62fdb944a8a41954349` |
| ResNet50 | `191601e4fd18927fb53abab49019560dae8c8dc061dca27d42a06db96022ceec` | `18d2c729bfd53450dc1b67983461a98ebb3dc0315a9f38e693aaddb0f301afbc` |
| SwinTiny | `a875fc5bfbd70deca1a3fbf73e21cd36a3a57c533694a1eadc83353fb8e89274` | `a6841fb6568bbf06c679a7dd84b5a74cb220872491f28971283d4a03ec5b23d4` |

The five released historical parents also lack the dataset identity fields required by current continuation code. They remain available for provenance; to run new continuation, train a new base checkpoint on the current data as described in [usage](USAGE.md#classifier-baseline-training). These provenance gaps do not by themselves establish data leakage or explain any metric differences.

Sources: [usage](USAGE.md), [model index](../checkpoints/models.csv), and [artifact mapping](native_baseline_lineage.csv).
