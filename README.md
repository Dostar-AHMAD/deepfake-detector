# Deepfake Image Detector

A deep learning project for detecting deepfake/AI-generated face images using EfficientNet-B0.

## Project Overview

This project implements a deepfake image detection system that:
- Classifies face images as **Real** or **Fake**
- Uses EfficientNet-B0 with transfer learning (pretrained on ImageNet)
- Provides explainability through Grad-CAM visualizations
- Includes a Streamlit web application for easy inference

## Features

- EfficientNet-B0 transfer learning
- Pretrained ImageNet weights
- Data augmentation pipeline
- Comprehensive evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Grad-CAM explainability visualizations
- Streamlit web application for inference
- Early stopping and learning rate scheduling
- Apple Silicon (MPS) support

## Project Structure

```
deepfake-detector/
├── data/
│   ├── raw/
│   │   ├── real/
│   │   └── fake/
│   └── processed/
│       ├── train/
│       ├── val/
│       └── test/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   └── efficientnet.py    # EfficientNet-B0 transfer learning
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── helpers.py
│   ├── config.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── gradcam.py
├── app/
│   └── streamlit_app.py
├── notebooks/
├── experiments/
├── saved_models/
├── reports/
│   ├── figures/
│   └── metrics/
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/deepfake-detector.git
cd deepfake-detector
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset

This project uses the **Kaggle 140k Real and Fake Faces** dataset.

| Split | Images | Description |
|-------|--------|-------------|
| Train | 100,000 | 50k real + 50k fake faces |
| Validation | 20,000 | 10k real + 10k fake faces |
| Test | 20,000 | 10k real + 10k fake faces |
| **Total** | **140,000** | |

## Training

```bash
# Train EfficientNet-B0
python src/train.py --model efficientnet --epochs 10

# Resume training
python src/train.py --model efficientnet --epochs 10 --resume
```

## Evaluation

```bash
python src/evaluate.py --model efficientnet
```

## Inference

```bash
# Predict single image
python src/predict.py --image path/to/face.jpg --model efficientnet

# Predict all images in a folder
python src/predict.py --folder path/to/images/ --model efficientnet
```

## Grad-CAM Explainability

```bash
python src/gradcam.py --image path/to/face.jpg --model efficientnet
```

## Web Application

```bash
streamlit run app/streamlit_app.py
```

## Configuration

All hyperparameters are in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| IMAGE_SIZE | 224 | Input image resolution |
| BATCH_SIZE | 32 | Training batch size |
| NUM_EPOCHS | 20 | Maximum training epochs |
| LEARNING_RATE | 1e-3 | Initial learning rate |
| EARLY_STOPPING_PATIENCE | 5 | Epochs to wait before stopping |
| FREEZE_BACKBONE_EPOCHS | 3 | Epochs with frozen backbone |
| FINE_TUNE_LR | 1e-4 | Learning rate for fine-tuning phase |

## Quick Start

```bash
# 1. Setup
source venv/bin/activate
pip install -r requirements.txt

# 2. Train
python src/train.py --model efficientnet --epochs 10

# 3. Evaluate
python src/evaluate.py --model efficientnet

# 4. Predict
python src/predict.py --image test_image.jpg --model efficientnet

# 5. Web App
streamlit run app/streamlit_app.py
```

## License

This project is for educational purposes (MSAI semester project).
