# Brain tumor segmentation and classification from MRI

Course project (Deep Learning, PyTorch). One network looks at a T1-weighted contrast-enhanced MRI slice and gives two answers:

1. **Where is the tumor?** A mask: tumor or not for every pixel (segmentation).
2. **What type is it?** Meningioma, glioma or pituitary tumor, one answer for the image (classification).

The model is a **U-Net with two outputs, written from scratch** and trained without pretrained weights.
It is compared with a simple baseline: a fully connected network (MLP) that sees only a small square around each pixel.

**Research question:** can one U-Net find the tumor and name its type, and how much better is it than a simple network?

![Demo: MRI slice, tumor probability, outline and type](results/demo/243.png)

## Results

Test set: 462 images of 34 patients that were not used for training or model selection.

### Where is the tumor?

**Dice** measures the overlap with the mask of the dataset: 0 = no overlap, 1 = identical.

| Model | Parameters | Val Dice | **Test Dice** | Median | IoU | Meningioma | Glioma | Pituitary | Missed (Dice < 0.1) |
|---|---|---|---|---|---|---|---|---|---|
| MLP, 9×9 square | 19,012 | 0.156 | **0.181** | 0.087 | 0.118 | 0.452 | 0.069 | 0.149 | 53.5% |
| **U-Net** | 7,764,004 | 0.763 | **0.792** | 0.884 | 0.703 | 0.913 | 0.704 | 0.841 | 5.4% |

- **MLP**: simple neural baseline. Fully connected layers look at the 9×9 square around a pixel and decide about its center. The type comes from the average over all pixels.
- **U-Net**: convolutional network, one pixel of the mask sees up to 204×204 pixels. MLP and U-Net use the same data, loss and training settings.

![Both networks on the same test images](results/comparison.png)

**Why does the MLP lose?** The skull and normal tissue are bright too. Through a 9×9 square they look similar to a tumor.

### What type is it?

The U-Net names the correct type for **433 of 462 test images (93.7%)**. Always answering "glioma", the most frequent type,
would give 47.8%, the MLP reaches 64.1%. Rows of the table are the true types, columns are the answers of the U-Net:

| True type | Meningioma | Glioma | Pituitary | Correct |
|---|---|---|---|---|
| meningioma | 107 | 0 | 0 | 100% |
| glioma | 22 | 199 | 0 | 90% |
| pituitary | 7 | 0 | 127 | 95% |

### Where does the U-Net fail?

Mostly on gliomas: 19 of the 25 missed tumors (of 462) are gliomas. Some of them have no clear bright border.

![Worst results](results/unet/test_worst.png)

### Comparison with published results

Test Dice of single encoder-decoder networks on the same dataset:

| Network | All | Meningioma | Glioma | Pituitary |
|---|---|---|---|---|
| LinkNet, [Sobhaninia et al., 2018](https://arxiv.org/abs/1809.07786) | 0.73 | | | |
| QuickTumorNet, [Maas et al., 2020](https://arxiv.org/abs/2012.12410) | 0.74 | 0.86 | 0.64 | 0.83 |
| U-Net, this project | 0.79 | 0.91 | 0.70 | 0.84 |

The comparison is only approximate: the test images are different, and QuickTumorNet gives a type to every pixel, so its Dice also counts mistakes in the type.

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
- **Type head**: averages the 512 deepest channels over the image, one linear layer gives three numbers, one per tumor type.
- **Loss**: pixel-wise cross-entropy + (1 − Dice) for the mask, plus cross-entropy for the type.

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
  asserts that no patient ID is in two parts every time it loads the file.
- **Preprocessing.** Each image is scaled to [0, 1] by its own minimum and 99.5th percentile, then resized
  to 256×256.
- **Augmentation** (train only): flip, rotation, shift up to 5%, size 90 to 110%, brightness and contrast ±15%, light blur. The mask moves
  together with its image.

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
python train.py --config configs/unet.yaml --more    # second stage
python evaluate.py --config configs/unet.yaml --checkpoint checkpoints/unet.pt
python predict.py --image data/processed/images/243.png
```

**Live demo** in the browser, with both networks side by side (needs the data and both checkpoints).
The button "Upload image" opens your own PNG or JPG picture:

```
python demo.py
```

Baseline and the comparison of both networks:

```
python train.py --config configs/mlp.yaml
python train.py --config configs/mlp.yaml --more
python evaluate.py --config configs/mlp.yaml --checkpoint checkpoints/mlp.pt
python compare.py
```

Useful options:

- `train.py --quick`: 2 epochs on 320 images, only to show that training runs. Saved as `quick_<name>`.
- `train.py --run-name my_test`: after changing a config, saves to a new name and keeps the original results.
- `evaluate.py --split val`: for experiments. The test set is meant to be used once per final model.
- `python scripts/check_shapes.py`: prints the tensor shape after every layer.

### Trained checkpoints

To run the evaluation and the demo without training, download the checkpoints from the [v4.0 release](https://github.com/yelaman1x9/brain-tumor-mri/releases/tag/v4.0):

```
curl -L --create-dirs -o checkpoints/unet.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v4.0/unet.pt
curl -L --create-dirs -o checkpoints/mlp.pt https://github.com/yelaman1x9/brain-tumor-mri/releases/download/v4.0/mlp.pt
```

In Windows PowerShell 5.1 type `curl.exe` instead of `curl`.

## How to check the results

1. Install the packages, prepare the data and download the checkpoints (sections above).
2. Run `evaluate.py` for `unet` and `mlp`. It calculates the test results again and writes them to `results/<method>/`.
3. Run `git status`. If no file in `results/` changed, the numbers are the same as in this repository. On another GPU the last digits can differ.

`results/<method>/test_predictions.csv` has the Dice and the predicted type of every test image, so the tables can also be calculated without a GPU.

## Training setup

Input 1×256×256, outputs 1×256×256 (mask) and 3 (type), channels 32-64-128-256-512. Adam, batch size 16, seed 42 with
deterministic PyTorch operations. Two stages, both in the config:

1. `train`: 50 epochs, the learning rate falls from 0.001 to 0, rotation up to ±10°.
2. `more`: 30 more epochs from the best checkpoint, the learning rate falls from 0.0003 to 0, rotation up to ±25°, 30% of the images slightly blurred.

The checkpoint with the best validation Dice is kept. The setup was chosen on the validation patients:

| Version | Val Dice | Val type accuracy |
|---|---|---|
| 1. first version: flip, rotation up to 10 degrees | 0.734 | 92.7% |
| 2. + shift, size, brightness and falling learning rate | 0.744 | 94.2% |
| 3. + 30 epochs, rotation up to 25 degrees, light blur | 0.763 | 94.6% |

Several things changed at once and every version was trained once, so the effect of a single change is not known.

Best epochs: U-Net 78 of 80, MLP 32 of 77. The MLP uses the same settings.

## Files

```
configs/                unet.yaml and mlp.yaml: all hyperparameters
src/models.py           the U-Net and the MLP with tensor shapes in comments
src/segmentation.py     dataset with masks and types, augmentation, loss, Dice and IoU
src/dataset.py          image preprocessing, split loading
src/train_utils.py      seed, configs, checkpoints
src/plots.py            figures
scripts/                data download, conversion, split, shape check, architecture figure
train.py, evaluate.py, predict.py
demo.py, demo.html      live demo in the browser
compare.py              table and picture with both networks
splits.csv              fixed patient-level split
results.ipynb           all results and figures in one notebook (reads results/, no training)
results/<method>/       history, curves, test metrics, predictions, pictures
results/experiments/    validation results of the three training versions
docs/Yelaman Serikov report journal.docx  written report as a journal manuscript (IEEE Access format)
                                          with a course cover page (also as .pdf)
docs/Yelaman Serikov presentation.pptx    16 slides with speaker notes (also as .pdf and .docx)
```

`data/` and `checkpoints/` are not in the repository; the checkpoints are attached to the release.
Earlier versions: [v3.1](https://github.com/yelaman1x9/brain-tumor-mri/releases/tag/v3.1) (mask only) and [v2.0](https://github.com/yelaman1x9/brain-tumor-mri/releases/tag/v2.0).

## References

The sources cited in the report (author and year in the text).

1. International Agency for Research on Cancer, “Brain, central nervous system: fact sheet,” Global Cancer Observatory, GLOBOCAN 2024 estimates. https://gco.iarc.who.int/today
2. B. H. Menze et al., “The multimodal brain tumor image segmentation benchmark (BRATS),” IEEE Trans. Med. Imaging, vol. 34, no. 10, pp. 1993–2024, 2015. doi: 10.1109/TMI.2014.2377694
3. J. Cheng, “Brain tumor dataset,” Figshare, 2017. doi: 10.6084/m9.figshare.1512427.v8
4. J. Cheng et al., “Enhanced performance of brain tumor classification via tumor region augmentation and partition,” PLOS ONE, vol. 10, no. 10, e0140381, 2015. doi: 10.1371/journal.pone.0140381
5. D. Ciresan, A. Giusti, L. Gambardella, J. Schmidhuber, “Deep neural networks segment neuronal membranes in electron microscopy images,” in NIPS 25, 2012.
6. O. Ronneberger, P. Fischer, T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in MICCAI, LNCS 9351, pp. 234–241, 2015. doi: 10.1007/978-3-319-24574-4_28
7. Z. Sobhaninia et al., “Brain tumor segmentation using deep learning by type specific sorting of images,” 2018. arXiv: 1809.07786
8. A. Chaurasia, E. Culurciello, “LinkNet: Exploiting encoder representations for efficient semantic segmentation,” in VCIP, 2017. arXiv: 1707.03718
9. B. Maas, E. Zabeh, S. Arabshahi, “QuickTumorNet: Fast automatic multi-class segmentation of brain tumors,” 2020. arXiv: 2012.12410
10. F. Isensee et al., “nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation,” Nature Methods, vol. 18, pp. 203–211, 2021. doi: 10.1038/s41592-020-01008-z
11. S. Ioffe, C. Szegedy, “Batch normalization: Accelerating deep network training by reducing internal covariate shift,” in ICML, PMLR 37, pp. 448–456, 2015.
12. A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in NeurIPS 32, 2019. arXiv: 1912.01703
13. F. Milletari, N. Navab, S.-A. Ahmadi, “V-Net: Fully convolutional neural networks for volumetric medical image segmentation,” in 3DV, pp. 565–571, 2016. doi: 10.1109/3DV.2016.79
14. D. P. Kingma, J. Ba, “Adam: A method for stochastic optimization,” in ICLR, 2015. arXiv: 1412.6980
