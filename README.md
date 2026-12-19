# Brain tumor segmentation from MRI

Course project (Deep Learning, PyTorch). The network looks at a T1-weighted contrast-enhanced MRI slice and decides for
**every pixel** whether it belongs to a tumor. The main model is a **U-Net written from scratch** and trained without pretrained weights.
It is compared with two simple baselines: a brightness threshold and a fully connected network.

**Research question:** how much do simple methods lose against a U-Net, and why?

![Demo: MRI slice, tumor probability, answer](results/demo/243.png)

## Results

Test set: 462 images of 34 patients that were not used for training or model selection.
**Dice** measures the overlap with the mask of the dataset: 0 = no overlap, 1 = identical.

| Model | Parameters | Val Dice | **Test Dice** | Median | IoU | Meningioma | Glioma | Pituitary | Missed (Dice < 0.1) |
|---|---|---|---|---|---|---|---|---|---|
| Otsu threshold | 0 | 0.069 | **0.070** | 0.055 | 0.037 | 0.067 | 0.096 | 0.031 | 75.8% |
| MLP, 9×9 square | 18,817 | 0.182 | **0.206** | 0.110 | 0.139 | 0.498 | 0.078 | 0.186 | 48.1% |
| **U-Net** | 7,762,465 | 0.731 | **0.752** | 0.848 | 0.653 | 0.888 | 0.657 | 0.800 | 5.4% |

- **Otsu threshold**: classical baseline without a neural network. Every pixel brighter than an automatic threshold is marked.
- **MLP**: simple neural baseline. Fully connected layers look at the 9×9 square around a pixel and decide about its center.
- **U-Net**: convolutional network, sees a large part of the image. MLP and U-Net use the same data, loss and training settings.

![Three methods on the same test images](results/comparison.png)

**Why do the simple methods lose?** The skull and normal tissue are bright too. Brightness alone (Otsu) or a 9×9 square (MLP) is
not enough to tell them from a tumor.

### Where does the U-Net fail?

![Dice by tumor size and type](results/unet/test_by_size.png)

The tumor type matters more than the size. Gliomas have the lowest Dice in every size group, and 20 of the 25 missed tumors are gliomas.

### Comparison with published results

Test Dice of single encoder-decoder networks on the same dataset:

| Network | All | Meningioma | Glioma | Pituitary |
|---|---|---|---|---|
| LinkNet, [Sobhaninia et al., 2018](https://arxiv.org/abs/1809.07786) | 0.73 | | | |
| QuickTumorNet, [Maas et al., 2020](https://arxiv.org/abs/2012.12410) | 0.74 | 0.86 | 0.64 | 0.83 |
| U-Net, this project | 0.75 | 0.89 | 0.66 | 0.80 |

The test images are different and QuickTumorNet also predicts the tumor type, so the comparison is only approximate.
Later work reports [0.77 to 0.80](https://arxiv.org/abs/2002.01975), but with a random split of images, not patients.

More pictures: `results/unet/test_examples.png` (outlines), `results/unet/progress.png` (how the prediction improves during training), `results/unet/test_worst.png`
(failures).

**Limitations.** One split and one seed. 34 test patients are few, and slices of one patient are not
independent. Every image in the dataset contains a tumor, so the network was never tested on healthy brains. All images come
from two hospitals in China. This is a course project, not a medical tool.

## How the U-Net works

![Architecture](results/unet/architecture.png)

- **Encoder**: two convolutions per level, then max pooling. The image gets smaller, the network learns *what* is there.
- **Decoder**: transposed convolutions restore the size, the network decides *where* it is.
- **Skip connections**: copy fine details from the encoder to the decoder. The idea is more precise borders.
- **Loss**: pixel-wise cross-entropy + (1 − Dice).

The code is in [src/models.py](src/models.py), with the tensor shape after every step.

## Data

[Figshare brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
by Jun Cheng et al.: 3064 slices from 233 patients.

| Class | Images | Patients | Train / val / test images | Train / val / test patients |
|---|---|---|---|---|
| meningioma | 708 | 82 | 492 / 109 / 107 | 58 / 12 / 12 |
| glioma | 1426 | 89 | 990 / 215 / 221 | 63 / 13 / 13 |
| pituitary | 930 | 62 | 656 / 140 / 134 | 44 / 9 / 9 |
| **total** | **3064** | **233** | **2138 / 464 / 462** | **165 / 34 / 34** |

- **Split by patient.** Slices of one patient look alike, so a random split of images would leak
  information into the test set. [splits.csv](splits.csv) is fixed; the code
  asserts that no patient is in two parts every time it loads the file.
- **Preprocessing.** Each image is scaled to [0, 1] by its own minimum and 99.5th percentile, then resized
  to 256×256.
- **Augmentation** (train only): horizontal flip, rotation up to ±10°. The mask moves together with its image.

## Setup

Tested on Windows 11, Python 3.12, PyTorch 2.14.1 (CUDA 12.6), NVIDIA RTX 2060 SUPER (8 GB).
With [uv](https://docs.astral.sh/uv/), from the project folder:

```
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match
```

Without uv, with Python 3.12 installed: `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.

Check the GPU: `python -c "import torch; print(torch.cuda.is_available())"`

## Prepare the data

```
python scripts/download_data.py    # downloads 880 MB from Figshare, checks MD5, unpacks to data/raw
python scripts/prepare_data.py     # .mat -> 16-bit PNG + data/processed/metadata.csv, prints a data report
python scripts/prepare_masks.py    # tumor masks -> data/processed/masks
python scripts/make_splits.py      # recreates splits.csv (already in the repository, same result)
```

If the automatic download fails, download the four `brainTumorDataPublic_*.zip` files from the Figshare
page into `data/raw/zips` and run `download_data.py` again: it verifies and unpacks them.

## Train, evaluate, demo

```
python train.py --config configs/unet.yaml
python evaluate.py --config configs/unet.yaml --checkpoint checkpoints/unet.pt
python predict.py --image data/processed/images/243.png
```

**Live demo** in the browser, with all three methods side by side (needs the data and both checkpoints):

```
python demo.py
```

Baselines and the comparison of all three methods:

```
python otsu.py
python train.py --config configs/mlp.yaml
python evaluate.py --config configs/mlp.yaml --checkpoint checkpoints/mlp.pt
python compare.py
python analyze_errors.py
```

Useful options:

- `train.py --quick`: 2 epochs on 320 images, only to show that training runs. Saved as `quick_<name>`.
- `train.py --run-name my_test`: after changing a config, saves to a new name and keeps the original results.
- `evaluate.py --split val`: for experiments. The test set is meant to be used once per final model.
- `python scripts/check_shapes.py`: prints the tensor shape after every layer.

### Trained checkpoints

To run the evaluation and the demo without training, download the checkpoints from the [v3.1 release](https://github.com/yelaman1x9/brain-tumor-mri/releases/tag/v3.1):

```
curl -L --create-dirs -o checkpoints/unet.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v3.1/unet.pt
curl -L --create-dirs -o checkpoints/mlp.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v3.1/mlp.pt
```

In Windows PowerShell 5.1 type `curl.exe` instead of `curl`.

## Training setup

Input 1×256×256, output 1×256×256, channels 32-64-128-256-512. Adam, learning rate 1e-3, batch size 16, up to 50 epochs,
early stopping on validation Dice (patience 10), seed 42 with deterministic PyTorch operations.
Best epochs: U-Net 35 of 45, MLP 36 of 46. The MLP uses the same settings.

## Files

```
configs/                unet.yaml and mlp.yaml: all hyperparameters
src/models.py           the U-Net and the MLP with tensor shapes in comments
src/segmentation.py     dataset with augmentation, loss, Dice and IoU
src/dataset.py          image preprocessing, split loading
src/train_utils.py      seed, configs, checkpoints
src/plots.py            figures
scripts/                data download, conversion, split, shape check, architecture figure
train.py, evaluate.py, predict.py
demo.py, demo.html      live demo in the browser
otsu.py                 baseline without a neural network
compare.py              table and picture with all three methods
analyze_errors.py       U-Net results by tumor size and type
splits.csv              fixed patient-level split
results.ipynb           all results and figures in one notebook (reads results/, no training)
results/<method>/       history, curves, test metrics, predictions, pictures
docs/report.docx        written report with 16 references (also as report.pdf)
docs/presentation.pptx  slides for the defense with speaker notes (also as presentation.pdf)
```

`data/` and `checkpoints/` are not in the repository; the checkpoints are attached to the release.
An earlier version of the project, which also classified the tumor type, is kept as [v2.0](https://github.com/yelaman1x9/brain-tumor-mri/releases/tag/v2.0).
