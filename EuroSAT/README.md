# EuroSAT: Satellite Image Classification

We classify Sentinel-2 satellite images (EuroSAT RGB, 27,000 images, 10 classes)
and compare three methods: SIFT + bag of visual words + SVM, a two-layer CNN,
and a fine-tuned ResNet-50.

## Files

- `data.py`: loads the images and splits them into train / validation / test sets (72 / 8 / 20).
- `bovw.py`: extracts SIFT features, builds visual vocabularies and trains SVM classifiers (k = 10, 100, 500).
- `cnn.py`: defines the two-layer CNN and the training loop.
- `resnet.py`: fine-tunes a pretrained ResNet-50.
- `plots.py`: generates figures using the dataset and saved results.
- `climate_analysis.py`: uses the data in the data folder to analyse the correlation between green areas and temperature increase.

## Setup

Python 3.10 and an NVIDIA GPU are used for the experiments.
The neural network scripts require CUDA; `resnet.py` also uses BF16 mixed precision.

Install the basic dependencies:

```bash
pip install numpy pillow scikit-learn opencv-python matplotlib
```

Install CUDA-enabled versions of `torch` and `torchvision` using the instructions
at https://pytorch.org/get-started/locally/.

Download `EuroSAT_RGB.zip` from https://doi.org/10.5281/zenodo.7711810 and unzip it.
Then change two paths to own folders:

- `IMG_DIR` in `data.py`: the directory containing the ten class folders.
- `torch.hub.set_dir(...)` in `resnet.py`: the cache directory for pretrained weights.

The image cache is created automatically on the first run.
ResNet-50 pretrained weights are downloaded if they are not already cached.

For `climate_analysis.py`, it's also required to install the following dependencies:

```bash
pip install rasterio seaborn pandas statsmodels scipy
```

## Run

Run the scripts from the project directory in this order:

```bash
python bovw.py
python cnn.py       # about 2 minute
python resnet.py    # about 15 minutes
python plots.py
```

The reported training times are approximate measurements on an RTX 5060 laptop GPU;
runtime varies by hardware.

Predictions are saved in `results/`, and figures in `figures/`.
The ResNet-50 model weights are also saved in `results/resnet50.pt`.

## Results

Test accuracy on 5,400 images:

| Method | Accuracy |
|---|---:|
| BoVW + SVM, k = 10 | 56.15% |
| BoVW + SVM, k = 100 | 69.20% |
| BoVW + SVM, k = 500 | 71.63% |
| Two-layer CNN | 92.37% |
| Fine-tuned ResNet-50 | 98.54% |

A larger visual vocabulary improves BoVW performance in these experiments.
Fine-tuned ResNet-50 achieves the highest accuracy, which is why it's the model used in `climate_analysis.py`.

## AI use

Most content of the `plots.py` file is written by AI. Except that, AI is only used to debug and to learn (introducing functions syntax, introducing related libraries and packages...) 

## Reference

P. Helber, B. Bischke, A. Dengel, and D. Borth,
“EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover
Classification,” IEEE Journal of Selected Topics in Applied Earth Observations
and Remote Sensing, 2019.
