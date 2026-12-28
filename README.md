# Real or generated? Deepfake face detection

Detecting GAN-generated faces with a specialist CNN (EfficientNet-B0), a foundation model (CLIP ViT-B/32 with a
linear probe), and a robust EfficientNet trained on damaged images. Compared on accuracy, robustness to everyday image
damage, training effort and serving cost.

Computer Vision course project by Dostar Ahmad (MSAI_110). It extends my Deep Learning course project, which trained
the first EfficientNet-B0 on the same dataset.

## Results at a glance

20,000 test images (half real, half fake), GTX 1660 SUPER. Full details: [reports/RESULTS.md](reports/RESULTS.md).

| | EfficientNet-B0 | EfficientNet-B0 (robust) | CLIP linear probe |
|---|---|---|---|
| Test accuracy | 99.935% | 99.910% | 94.575% |
| Mistakes in 20,000 | 13 | 18 | 1,085 |
| Fakes caught (recall) | 99.90% | 99.95% | 94.75% |
| ROC-AUC | 0.999999 | 0.9999 | 0.9878 |
| Worst accuracy under damage | 50.0% (blur, downscale) | 94.84% (noise 0.1) | 70.0% (JPEG 30) |
| Trained / total weights | 4.66 M / 4.66 M | 4.66 M / 4.66 M | 1,026 / 87.85 M |
| Training time | 65.3 min | 88.2 min | 7.5 min |
| GPU throughput (batch 128) | 1,047 images/s | 1,048 images/s | 322 images/s |
| Weights file | 18.8 MB | 18.8 MB | 351.4 MB |

**Main lesson:** near-perfect accuracy on clean images is not robustness. The original EfficientNet relies on fine
pixel detail: a Fourier analysis shows the largest real-vs-generated gap sits in the fine-detail bands, exactly what
blur and downscaling remove. Training on damaged images fixes nearly all of it: the robust model keeps 99.91% on
clean images and never drops below 94.8%, beating CLIP at every damage level, at the same serving cost.

## What is where

| Path | What it is |
|---|---|
| [notebooks/deepfake_analysis.ipynb](notebooks/deepfake_analysis.ipynb) | End-to-end walkthrough: data, models, training, live test, comparison, robustness, frequency analysis, Grad-CAM, mistakes (outputs saved; re-runs in a few minutes) |
| [app/streamlit_app.py](app/streamlit_app.py) | Demo app: three models side by side, face cropping, Grad-CAM, robustness lab, comparison |
| [Deepfake_Detection_Presentation.pptx](Deepfake_Detection_Presentation.pptx) | Slides with speaker notes, built by `create_ppt.py` from the result files |
| [reports/RESULTS.md](reports/RESULTS.md) | All results with explanations |
| [docs/VIVA_GUIDE.md](docs/VIVA_GUIDE.md) | Pitch, demo script, glossary, likely questions |
| `src/` | Training, evaluation, robustness, frequency analysis, benchmark, face cropping, Grad-CAM |
| `reports/metrics/`, `reports/figures/` | Every number and figure the project reports |
| `experiments/` | Training logs and histories per model |
| `tests/` | Unit tests (`pytest`) |
| `archive/` | Logs of the earlier MacBook run and a superseded CLIP run |
| [docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md) | Learning guide from basics: CNNs, transfer learning, ViT and CLIP, every way to adapt a pre-trained model (zero-shot to LoRA to full fine-tuning), robust training, frequency analysis, cost |
| [docs/MODEL_ARCHITECTURE.md](docs/MODEL_ARCHITECTURE.md) | Layer-by-layer reference for the three models, with measured weight counts |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Setup and run problems with fixes |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
pip install -r requirements.txt
```

Tested with Python 3.12.

**Trained models (needed for the demo).** The three `*_best.pth` files are too large for git, so they are attached to
this repository's `demo-assets` release. Log in to GitHub (`gh auth login`), then run this in the project folder:

```bash
gh release download demo-assets --pattern "*_best.pth" --dir saved_models
```

Or download them from the repository's Releases page and put them in `saved_models/`. The demo then runs offline, with or
without a GPU; its sample faces are in `app/samples/`.

**Dataset (only for training, evaluation and re-running the notebook):**

```bash
python src/download_data.py                 # Kaggle download with kagglehub, or: --zip path/to/archive.zip
```

The data goes to `data/processed/{train,val,test}/{real,fake}`. To train the models
yourself instead of downloading them, use the commands below. Apple Silicon (MPS) and CPU also work, more slowly.

## Reproduce

```bash
python src/train.py --model efficientnet --epochs 10          # about 65 min on a GTX 1660 SUPER
python src/train.py --model efficientnet_robust --epochs 10   # same recipe + damaged training images
python src/train_clip.py                                      # about 8 min
python src/evaluate.py --model all                            # metrics, confusion matrices, ROC curves, predictions
python src/robustness.py                                      # JPEG, blur, noise, downscale on all test images
python src/frequency.py                                       # Fourier analysis of real vs fake faces
python src/benchmark.py                                       # size, memory, speed, training cost
python create_ppt.py                                          # rebuild the slides from the results
```

## Use

```bash
streamlit run app/streamlit_app.py                                        # demo app at http://localhost:8501
python src/predict.py --image face.jpg --model efficientnet_robust        # one image (or --folder path/)
python src/gradcam.py --image face.jpg --model efficientnet               # Grad-CAM heatmap
python -m pytest -q                                                       # tests
```

## Data

Kaggle "140k Real and Fake Faces" (xhlulu): 70,000 real faces from FFHQ (Flickr) and 70,000 faces generated by
StyleGAN, aligned and cropped to 256 × 256. Fixed split: 100,000 train / 20,000 validation / 20,000 test.

## Limits

All fakes come from one generator and all real faces from one source, and the test set shares those sources, so the
results do not show how the models do on other generators (for example diffusion models) or on images from the
internet. See [reports/RESULTS.md](reports/RESULTS.md) for the full list.
