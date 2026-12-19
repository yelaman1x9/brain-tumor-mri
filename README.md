# Brain tumor classification and segmentation from MRI

Course project (Deep Learning, PyTorch). Two questions about a T1-weighted contrast-enhanced MRI slice:

- **Which tumor is it?** Classification into meningioma, glioma and pituitary tumor with three models.
- **Where is it?** Segmentation with a U-Net written from scratch.

![Demo: slice, tumor probability, answer](results/demo/243.png)

Classification models:

1. **MLP**: baseline on flattened pixels.
2. **CNN**: own convolutional network, trained from scratch.
3. **ResNet18**: pretrained on ImageNet and fine-tuned.

Segmentation model: **U-Net**, 7.8 million parameters, trained on the tumor masks of the dataset.

## Classification results

Test set: 462 images of 34 patients that were not used for training or model selection. The main metric is macro F1.

| Model | Parameters | Best epoch | Val macro F1 | Test accuracy | **Test macro F1** | F1 meningioma | F1 glioma | F1 pituitary |
|---|---|---|---|---|---|---|---|---|
| mlp | 8,455,171 | 13 | 0.5533 | 0.7143 | **0.5555** | 0.0000 | 0.7609 | 0.9057 |
| cnn | 538,851 | 5 | 0.8310 | 0.7965 | **0.7993** | 0.7159 | 0.7951 | 0.8871 |
| resnet18 | 11,178,051 | 6 | 0.9413 | 0.9502 | **0.9461** | 0.9043 | 0.9607 | 0.9732 |

Training curves, confusion matrices and error examples are in `results/<model>/`
(`curves.png`, `test_confusion_matrix.png`, `test_errors.png`).

**What the errors show**

| Model | Errors | Most frequent error (true → predicted) | Second |
|---|---|---|---|
| mlp | 132 | meningioma → glioma: 107 | pituitary → glioma: 14 |
| cnn | 94 | glioma → meningioma: 56 | pituitary → glioma: 13 |
| resnet18 | 23 | glioma → meningioma: 13 | pituitary → meningioma: 6 |

- Meningioma and glioma are the most confused pair for all three models.
- The MLP never predicts meningioma. In the trained network 496 of the 512 units of the first hidden layer
  output zero for every validation image (dying ReLU), so it keeps very little information about the image.
  The planned hyperparameters were kept, because changing them after seeing the test result would bias it.
- The CNN validation score jumps between epochs (0.48 to 0.83), so its result depends on the epoch chosen.
- ResNet18 errors are concentrated: 23 errors come from 7 of the 34 test patients, 15 of them from two patients.

**Limitations.** One split and one seed; 34 test patients are few, and slices of one patient are not
independent, so small differences in the scores should not be over-interpreted. All images come from two
hospitals in China. This is a course project, not a medical tool.

## Grad-CAM

`python gradcam.py` saves three-part pictures to `results/gradcam/<model>/`: the slice, the Grad-CAM heatmap for
the predicted class (red = high), and the tumor mask from the original `.mat` file. The models never saw the masks.
By default it takes 2 random test images per class (seed 42, different patients), the same for both models;
`--images 753.png 91.png` selects other test images. It needs `data/raw/mat`, `data/processed` and the checkpoints.

In these examples the heatmaps often do not match the tumor. The CNN reacts strongly to the background and the shape
of the head. ResNet18 looks at the brain, but its 7×7 feature map gives only a coarse location. A correct
prediction therefore does not prove that the model used the tumor. For the CNN, Grad-CAM is also less exact: its
linear layer has separate weights for every position, while Grad-CAM averages the gradient over positions.

## Segmentation results (U-Net)

Same patient split. Dice measures the overlap with the mask of the dataset: 0 = no overlap, 1 = identical.

| Test set (462 images, 34 patients) | All | Meningioma | Glioma | Pituitary |
|---|---|---|---|---|
| Average Dice | **0.752** | 0.888 | 0.657 | 0.800 |

Median Dice 0.848, average IoU 0.653. In 5% of the images the tumor is practically missed (Dice below 0.1).

![Random test images](results/unet/test_examples.png)

More pictures in `results/unet/`: `architecture.png` (scheme), `progress.png` (how the prediction improves during
training), `test_dice.png`, `test_worst.png`, `gradcam_vs_unet.png`.

The hottest point of the ResNet18 Grad-CAM is inside the tumor in 13% of the test images, for the U-Net in 90%.
This is not a fair competition: the U-Net learned from masks, ResNet18 only from class labels.
Every image in the dataset contains a tumor, so the U-Net was never tested on healthy brains.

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
  information into the test set. [splits.csv](splits.csv) is fixed and shared by all models; the code
  asserts that no patient is in two parts every time it loads the file.
- **Preprocessing.** Each image is scaled to [0, 1] by its own minimum and 99.5th percentile, then resized.
- **Augmentation** (train only, same for all models): horizontal flip, rotation up to ±10°.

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
python scripts/prepare_masks.py    # tumor masks for the U-Net -> data/processed/masks
python scripts/make_splits.py      # recreates splits.csv (already in the repository, same result)
```

If the automatic download fails, download the four `brainTumorDataPublic_*.zip` files from the Figshare
page into `data/raw/zips` and run `download_data.py` again: it verifies and unpacks them.

## Train, evaluate, demo

```
python train.py --config configs/mlp.yaml
python train.py --config configs/cnn.yaml
python train.py --config configs/resnet18.yaml

python evaluate.py --config configs/mlp.yaml --checkpoint checkpoints/mlp.pt
python evaluate.py --config configs/cnn.yaml --checkpoint checkpoints/cnn.pt
python evaluate.py --config configs/resnet18.yaml --checkpoint checkpoints/resnet18.pt

python predict.py --image data/processed/images/28.png --checkpoint checkpoints/resnet18.pt
```

U-Net and the full demo (type and place of the tumor for one image, picture saved to `results/demo/`):

```
python train_unet.py --config configs/unet.yaml
python evaluate_unet.py --config configs/unet.yaml --checkpoint checkpoints/unet.pt
python compare_gradcam_unet.py
python demo.py --image data/processed/images/243.png
```

`train_unet.py --quick` only shows that training runs: after 2 epochs the U-Net does not find tumors yet.

Useful options:

- `train.py --quick`: 2 epochs on 320 images, to show that everything runs. Saved as `quick_<name>`.
- `train.py --run-name my_test`: after changing a config, saves to a new name and keeps the original results.
- `evaluate.py --split val`: for experiments. The test set is meant to be used once per final model.
- `python scripts/check_shapes.py --config configs/cnn.yaml`: prints the tensor shape after every layer.

### Trained checkpoints

To run the evaluation, demo and Grad-CAM without training, download the four checkpoints (109 MB) from the
[v2.0 release](https://github.com/yelaman1x9/brain-tumor-mri/releases/tag/v2.0) into `checkpoints/`:

```
curl -L --create-dirs -o checkpoints/mlp.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v2.0/mlp.pt
curl -L --create-dirs -o checkpoints/cnn.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v2.0/cnn.pt
curl -L --create-dirs -o checkpoints/resnet18.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v2.0/resnet18.pt
curl -L --create-dirs -o checkpoints/unet.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v2.0/unet.pt
```

In Windows PowerShell 5.1 type `curl.exe` instead of `curl`.

## Training setup (classification)

| | MLP | CNN | ResNet18 |
|---|---|---|---|
| Input | 1×128×128 | 1×224×224 | 3×224×224 |
| Architecture | 16384 → 512 → 128 → 3, ReLU, dropout 0.5 | 4 × (Conv 3×3, BatchNorm, ReLU, MaxPool) with 32-64-128-256 channels, one linear layer | torchvision ResNet18, new 3-class layer, all layers trained |
| Parameters | 8,455,171 | 538,851 | 11,178,051 |
| Adam learning rate | 1e-3 | 1e-3 | 1e-4 |

Common: cross-entropy loss, batch size 32, up to 30 epochs, early stopping on validation macro F1
(patience 7), seed 42 with deterministic PyTorch operations. The CNN uses 224×224 so that small tumors
stay visible and the comparison with ResNet18 is at equal resolution.

## Training setup (U-Net)

Input 1×256×256, output 1×256×256. Channels 32-64-128-256-512, skip connections, transposed convolutions.
Loss: pixel-wise cross-entropy + (1 - Dice). Adam, learning rate 1e-3, batch size 16, up to 50 epochs, early stopping
on validation Dice (patience 10), seed 42, the same augmentations as for classification.

## Files

```
configs/                  all hyperparameters (YAML)
scripts/                  data download, conversion, split, shape check
src/dataset.py            preprocessing, augmentations, DataLoader
src/models.py             the classifiers and the U-Net with tensor shapes in comments
src/train_utils.py        seed, epoch loop, checkpoints
src/metrics.py            macro F1, accuracy, confusion matrix
src/segmentation.py       U-Net dataset, loss, Dice and IoU
src/plots.py              figures
train.py, evaluate.py, predict.py, gradcam.py                      classification
train_unet.py, evaluate_unet.py, compare_gradcam_unet.py, demo.py  segmentation, full demo
splits.csv                fixed patient-level split
results.ipynb             all results and figures in one notebook (reads results/, no training)
results/gradcam/<model>/  slice, Grad-CAM heatmap and tumor mask side by side
docs/report.docx          written report with 10 references (also as report.pdf)
docs/presentation.pptx    slides for the defense with speaker notes (also as presentation.pdf)
results/summary.csv, .md  comparison table
results/<model>/          history.csv, curves.png, test_metrics.json, test_confusion_matrix.png,
                          test_confused_pairs.csv, test_predictions.csv, test_errors.png
```

`data/` and `checkpoints/` are not in the repository; the checkpoints are attached to the release.
