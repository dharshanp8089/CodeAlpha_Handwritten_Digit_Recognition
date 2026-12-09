# Handwritten Digit Recognition (MNIST CNN)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Test Accuracy](https://img.shields.io/badge/MNIST%20Test%20Accuracy-99.13%25-15803D)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://codealphahandwrittendigitrecognition-kbe2r9eicy5sy3u5sikrbg.streamlit.app/)

An end-to-end deep learning application for classifying handwritten digits (`0-9`) using a Convolutional Neural Network (CNN) trained on the MNIST dataset, paired with an OpenCV preprocessing pipeline and a custom-styled Streamlit web interface.

**Live App:** [https://codealphahandwrittendigitrecognition-kbe2r9eicy5sy3u5sikrbg.streamlit.app/](https://codealphahandwrittendigitrecognition-kbe2r9eicy5sy3u5sikrbg.streamlit.app/)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Model Architecture](#model-architecture)
- [Evaluation Results](#evaluation-results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Automated Testing](#automated-testing)
- [Future Enhancements](#future-enhancements)

---

## Overview

Raw handwritten digit images vary in resolution, stroke thickness, background color, and alignment. This project bridges the gap between raw user input and MNIST-trained inference by applying an automated OpenCV normalization pipeline before running predictions through a 2-block CNN classifier.

Users can interact with the model through a Streamlit web interface featuring an interactive HTML5 drawing pad, image file upload, live `28x28` preprocessed tensor inspection, class probability visualization, and evaluation benchmarks.

---

## Features

- **Interactive Draw Pad (`src/draw_component.py`)**: Bidirectional HTML5 canvas built with Streamlit Components v2 supporting pointer and touch input, smooth stroke rendering, stroke thickness presets (`Thin`, `Medium`, `Thick`), alignment grid toggle, `Undo` / `Clear` controls, and one-click sample digits (`0-9`).
- **Image Upload & Polarity Modes**: Accepts `PNG`, `JPG`, `JPEG`, `WEBP`, and `BMP` files with selectable background polarity (`Auto`, `Dark ink`, `Light ink`).
- **Live Tensor Inspection**: Displays the exact centered `28x28x1` grayscale input alongside `0-9` Softmax probabilities, confidence level, and inference latency.
- **Session History & Export**: Tracks predictions made during a session and supports one-click CSV download (`digit_classifications.csv`).
- **Benchmarks & Pipeline Views**: Dedicated tabs displaying MNIST test metrics, the confusion matrix heatmap, per-class precision/recall/F1 scores, and CNN layer details.
- **Reproducible CLI Workflows**: Separate command-line entry points for training (`train_model.py`) and evaluation (`evaluate_model.py`) with configurable arguments and automated artifact generation.

---

## Tech Stack

| Category | Technologies |
|---|---|
| **Deep Learning** | TensorFlow, Keras |
| **Computer Vision** | OpenCV (`opencv-python-headless`), Pillow |
| **Web Interface** | Streamlit (`st.components.v2`) |
| **Data & Metrics** | NumPy, Pandas, Scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Testing** | Python `unittest` |

---

## Dataset

- **Name**: MNIST Handwritten Digit Dataset (`tf.keras.datasets.mnist`)
- **Training Set**: 60,000 grayscale images (`28x28`)
- **Test Set**: 10,000 grayscale images (`28x28`)
- **Classes**: 10 (`0` through `9`)

---

## Preprocessing Pipeline

All inputs pass through `preprocess_image_with_preview()` in `src/preprocessing.py` so real-world drawings and uploads match MNIST conventions:

1. **Format & Alpha Normalization**: Validates 2D grayscale, RGB, and RGBA arrays; composites transparent PNG regions over a white background before converting to grayscale.
2. **Noise Reduction & Adaptive Binarization**: Applies a `5x5` Gaussian blur followed by Otsu thresholding, automatically detecting light vs. dark backgrounds from border pixel medians when `mode="auto"`.
3. **Connected-Component Filtering**: Suppresses small noise specks while preserving multi-stroke digit components.
4. **Aspect-Preserving Scaling**: Crops the tight bounding box around the digit and scales the longest dimension to `20px`.
5. **Center-of-Mass Alignment**: Places the digit inside a `28x28` canvas and shifts it by center of mass, then normalizes pixel intensities to `float32` in `[0.0, 1.0]`.

---

## Model Architecture

```text
Input (28, 28, 1)
  --> Conv2D (32 filters, 3x3, ReLU) --> MaxPooling2D (2x2)
  --> Conv2D (64 filters, 3x3, ReLU) --> MaxPooling2D (2x2)
  --> Flatten
  --> Dense (128 units, ReLU) --> Dropout (0.3)
  --> Dense (10 units, Softmax)
```

| Layer | Configuration | Output Shape |
|---|---|---|
| `input_image` | Grayscale normalized tensor | `(28, 28, 1)` |
| `conv1` + `pool1` | 32 filters (`3x3`, ReLU) + MaxPool (`2x2`) | `(13, 13, 32)` |
| `conv2` + `pool2` | 64 filters (`3x3`, ReLU) + MaxPool (`2x2`) | `(5, 5, 64)` |
| `flatten` | Flatten feature maps | `(1600,)` |
| `dense_128` + `dropout` | 128 units (ReLU) + Dropout (`0.3`) | `(128,)` |
| `output` | 10 units (Softmax) | `(10,)` |

---

## Evaluation Results

Evaluated on the full **MNIST Test Set (10,000 images)** via `python evaluate_model.py`:

| Metric | Score |
|---|---:|
| **Test Accuracy** | **99.13%** |
| **Test Loss** | **0.0273** |
| **Macro Avg Precision** | **0.9913** |
| **Macro Avg Recall** | **0.9912** |
| **Macro Avg F1-Score** | **0.9912** |

Generated evaluation artifacts are stored in:
- `outputs/confusion_matrix.png`
- `reports/evaluation_metrics.json`
- `reports/classification_report.txt`

### Confusion Matrix

![MNIST Test Set Confusion Matrix](outputs/confusion_matrix.png)

---

## Project Structure

```text
Handwritten_Digit_Recognition/
|-- .streamlit/
|   |-- config.toml                 # Streamlit theme and minimal toolbar settings
|-- models/
|   |-- handwritten_digit_model.keras
|-- outputs/
|   |-- confusion_matrix.png        # Evaluation confusion matrix heatmap
|-- reports/
|   |-- classification_report.txt   # Text per-class precision/recall/F1 report
|   |-- evaluation_metrics.json     # Structured JSON evaluation metrics
|-- src/
|   |-- __init__.py
|   |-- config.py                   # Paths, constants, and logging setup
|   |-- draw_component.py           # Streamlit Components v2 HTML5 drawing pad
|   |-- preprocessing.py            # OpenCV preprocessing & center-of-mass alignment
|   |-- model.py                    # CNN builder, loader, and inference helper
|   |-- train.py                    # Training pipeline and CLI
|   |-- evaluate.py                 # Evaluation pipeline, plotting, and CLI
|-- tests/
|   |-- test_app_helpers.py         # App helper and inference pipeline tests
|   |-- test_model.py               # Model contract and saved-weight inference tests
|   |-- test_preprocessing.py       # Preprocessing and edge-case tests
|-- app.py                          # Streamlit web application
|-- train_model.py                  # Training CLI entry point
|-- evaluate_model.py               # Evaluation CLI entry point
|-- preprocess_image.py             # Preprocessing compatibility facade
|-- pyproject.toml                  # Project metadata and linter settings
|-- requirements.txt                # Python package dependencies
|-- .gitignore
|-- README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/dharshanp8089/CodeAlpha_Handwritten_Digit_Recognition.git
cd CodeAlpha_Handwritten_Digit_Recognition
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Launch the Web Application

```bash
streamlit run app.py
```

### Train the Model

```bash
python train_model.py --epochs 5 --batch-size 64 --val-split 0.1 --seed 42
```

Available training CLI flags:
- `--epochs`: Number of training epochs (default: `5`)
- `--batch-size`: Mini-batch size (default: `64`)
- `--val-split`: Validation split ratio (default: `0.1`)
- `--output`: Output path for `.keras` model (default: `models/handwritten_digit_model.keras`)
- `--seed`: Random seed for reproducibility (default: `42`)
- `--no-plot`: Skip saving `outputs/training_history.png`

### Evaluate the Model

```bash
python evaluate_model.py
```

Available evaluation CLI flags:
- `--model-path`: Path to trained `.keras` model
- `--outputs-dir`: Directory for plots (`outputs/`)
- `--reports-dir`: Directory for JSON/TXT reports (`reports/`)

---

## Automated Testing

Run the full unit test suite (15 tests covering preprocessing edge cases, model contract, saved-model inference, and app helpers):

```bash
python -m unittest discover -s tests -v
```

---

## Future Enhancements

- Multi-digit segmentation for full-number / postal-code recognition.
- Lightweight TFLite or ONNX export for low-memory cloud deployment.
- Support for EMNIST extended character classes (`A-Z`, `a-z`).
