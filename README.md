# Numeral — Handwritten Digit Recognition

A deep learning web application and modular ML pipeline for classifying handwritten digits (`0–9`) using a Convolutional Neural Network (CNN) trained on the MNIST dataset, powered by OpenCV preprocessing and a custom-styled Streamlit interface.

---

## Key Capabilities

- **Editorial Website UI in Streamlit (`app.py` + `.streamlit/config.toml`)**:
  - Custom light-paper theme, top navigation bar, clean underline tabs (**Studio**, **Benchmarks**, **Pipeline & Architecture**), and hidden boilerplate Streamlit chrome.
  - **Interactive Draw Pad (`src/draw_component.py`)**: Bidirectional HTML5 canvas built with Streamlit Components v2 featuring smooth Bezier strokes, stroke width presets, alignment grid toggle, undo/clear controls, and clickable sample digits (`0–9`).
  - **Image Upload & Polarity Detection**: Supports `PNG`, `JPG`, `JPEG`, `WEBP`, and `BMP` uploads with `Auto`, `Dark ink`, and `Light ink` background modes.
  - **Live Inspection & Export**: Displays the exact `28 × 28 × 1` normalized tensor sent to the CNN, `0–9` Softmax probability bars, inference latency, session history CSV export, confusion matrix, and per-class metrics.
- **MNIST-Aligned Preprocessing (`src/preprocessing.py`)**: Supports 2D grayscale, RGB, and RGBA inputs (with alpha compositing), adaptive polarity detection, connected-component noise filtering, aspect-preserving resizing, and center-of-mass alignment.
- **CLI Training & Evaluation**: Reproducible training (`EarlyStopping`, `ReduceLROnPlateau`, random seed) via `train_model.py`, plus automated evaluation reports via `evaluate_model.py`.

---

## Model Architecture & Benchmarks

```text
Input (28 × 28 × 1)
  └─▶ Conv2D (32 filters, 3×3, ReLU) ─▶ MaxPooling2D (2×2)
  └─▶ Conv2D (64 filters, 3×3, ReLU) ─▶ MaxPooling2D (2×2)
  └─▶ Flatten
  └─▶ Dense (128 units, ReLU) ─▶ Dropout (0.3)
  └─▶ Dense (10 units, Softmax)
```

Evaluated on the **MNIST Test Set (10,000 images)**:

| Metric | Value |
|---|---:|
| **Test Accuracy** | **99.13%** |
| **Test Loss** | **0.0273** |
| **Macro Avg F1-Score** | **0.9912** |
| **Weighted Avg F1-Score** | **0.9913** |

---

## Project Structure

```text
Handwritten_Digit_Recognition/
├── .streamlit/
│   └── config.toml                 # Light editorial theme & minimal toolbar
├── models/
│   └── handwritten_digit_model.keras
├── outputs/
│   └── confusion_matrix.png        # Generated confusion matrix heatmap
├── reports/
│   ├── classification_report.txt   # Text classification report
│   └── evaluation_metrics.json     # Structured JSON evaluation metrics
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, hyperparameters, logging setup
│   ├── draw_component.py           # Streamlit Components v2 HTML5 drawing pad
│   ├── preprocessing.py            # OpenCV preprocessing & center-of-mass alignment
│   ├── model.py                    # CNN builder, loader, inference helper
│   ├── train.py                    # Training pipeline & CLI
│   └── evaluate.py                 # Evaluation pipeline, reporting & CLI
├── tests/
│   ├── test_app_helpers.py         # App inference & rendering helper tests
│   ├── test_model.py               # Model architecture & inference tests
│   └── test_preprocessing.py       # Preprocessing & edge-case tests
├── app.py                          # Streamlit web application
├── train_model.py                  # Training CLI entry point
├── evaluate_model.py               # Evaluation CLI entry point
├── preprocess_image.py             # Preprocessing compatibility facade
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### 1. Create and Activate a Virtual Environment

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

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Launch the Streamlit Web Application

```bash
streamlit run app.py
```

### Train the Model

```bash
python train_model.py --epochs 5 --batch-size 64 --val-split 0.1 --seed 42
```

### Evaluate the Model

```bash
python evaluate_model.py
```

### Run Automated Tests

```bash
python -m unittest discover -s tests -v
```
