# Third-party components

Project-authored code, documentation, and the SPOD-DR checkpoints distributed
with this repository's releases are provided under the MIT License; see LICENSE.

Dependencies are installed separately: PyTorch, torchvision, timm, NumPy, Pillow,
SciPy, scikit-learn, safetensors and the packages in requirements-training.txt.
Their own licenses apply; retain notices required by the versions distributed.

Public pretrained initialization sources and revisions are listed in
[checkpoints/public_initialization.json](checkpoints/public_initialization.json).
Third-party pretrained weights, images, and labels retain their original licenses.
Study membership tables and derived evaluation predictions accompany the code;
obtain original dataset images and full local image/cache manifests under the
applicable dataset terms. Retain inherited notices in source files.

## Method-figure illustration

The input illustration in `docs/assets/spod-dr/method-overview.svg` and its PNG
preview comes from the repository's cover illustration. The method overview
illustrates the model architecture and training workflow described in manuscript
Figures 1 and 2, respectively.

## DDR photographs, annotations, and reference labels
The fundus photographs and lesion annotations in manuscript Figures 3 and 6 and the DDR reference labels in `ci-inputs.zip` originate from the [OIA-DDR dataset](https://github.com/nkicsl/DDR-dataset) by Tao Li et al., [Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening](https://doi.org/10.1016/j.ins.2019.06.011) (2019). The figures add crops, model predictions, and Grad-CAM overlays. The DDR material and the adapted figures are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## IDRiD and MESSIDOR-2 reference labels

IDRiD reference grades in the evaluation predictions are from Porwal et al.,
[Indian Diabetic Retinopathy Image Dataset](https://doi.org/10.21227/H25W98)
(2018), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

MESSIDOR-2 reference grades come from [Google Brain's DR grade release](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades).
The original fundus images are available from [the MESSIDOR-2 dataset page](https://www.adcis.net/en/third-party/messidor2/) under its dataset terms.
