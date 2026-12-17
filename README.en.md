# Art Style Classifier with CNN & Grad-CAM

**Language / Idioma:** [Español](README.md) | **English**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%20%2F%20Keras%202-FF6F00)
![Gradio](https://img.shields.io/badge/Demo-Gradio-orange)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)

Automated artwork classification system across **6 artistic movements** using Convolutional Neural Networks (*Transfer Learning* + *Fine-Tuning* with **ResNet50V2**), visual explainability via **Grad-CAM**, an interactive **Gradio** web interface, and CLI inference.

---

## Supported Art Movements

* **Abstract Expressionism** (`Abstract_Expressionism`)
* **Cubism** (`Cubism`)
* **Impressionism** (`Impressionism`)
* **Pop Art** (`Pop_Art`)
* **Realism** (`Realism`)
* **Ukiyo-e** (`Ukiyo_e`)

---

## Results & Experiments

The final model was trained on a filtered **WikiArt** subset (**12,274 images**, 80/20 split with `class_weight='balanced'` to mitigate class imbalance).

### Model Comparison (Validation: 2,452 images)

| Model | Stage | Accuracy | Time (s) |
| :--- | :--- | :---: | :---: |
| **`ResNet50V2` (Fine-Tuned)** | **2. Optimization** | **72.15%** | 5062.47 |
| `Hybrid SVM (RBF)` + `ResNet50V2 FT` | 3. Hybrid | 70.60% | 87.42 |
| `Hybrid RandomForest` + `ResNet50V2 FT` | 3. Hybrid | 69.62% | 37.63 |
| `ResNet50V2` Base (Frozen) | 1. Selection | 66.27% | 5446.83 |
| `MobileNetV2` Base (Frozen) | 1. Selection | 63.74% | 4083.92 |
| `VGG16` Base (Frozen) | 1. Selection | 53.83% | 5417.27 |

### Per-Style Metrics (`ResNet50V2 Fine-Tuned`)

| Style | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Abstract_Expressionism` | 0.73 | 0.67 | 0.70 | 500 |
| `Cubism` | 0.78 | 0.77 | 0.77 | 440 |
| `Impressionism` | 0.71 | 0.73 | 0.72 | 485 |
| `Pop_Art` | 0.58 | 0.68 | 0.63 | 296 |
| `Realism` | 0.70 | 0.70 | 0.70 | 498 |
| `Ukiyo_e` | 0.82 | 0.79 | 0.80 | 233 |

<p align="center">
  <img src="assets/model_comparison.png" alt="Final Model Comparison" width="760"/>
</p>

<p align="center">
  <img src="assets/training_curves_finetuned.png" alt="Fine-Tuning Training Curves" width="760"/>
</p>

<p align="center">
  <img src="assets/confusion_matrix_finetuned.png" alt="Fine-Tuned Confusion Matrix" width="580"/>
</p>

> Full details of the experimental progression and lessons learned are documented in [`notebooks/01_experimentos_y_analisis.ipynb`](notebooks/01_experimentos_y_analisis.ipynb).

---

## Repository Structure

```text
clasificador-arte-cnn/
├── app/
│   └── app.py                           # Interactive Gradio + Grad-CAM web UI
├── assets/                              # Real experiment plots
├── models/                              # .keras weights (gitignored; download separately)
├── notebooks/
│   ├── 01_experimentos_y_analisis.ipynb # Structured summary of results & metrics
│   └── 02_demo_inferencia.ipynb         # Inference & Grad-CAM heatmap demo
├── samples/                             # 23 sample artworks across 6 styles
├── scripts/
│   └── filter_wikiart.py                # CLI helper to filter styles from WikiArt
├── src/
│   ├── config.py                        # Classes, constants, and path resolution
│   ├── data.py                          # Cleaning, artist-grouped split, and preprocessing
│   ├── models.py                        # Model factory, fine-tuning, and HDF5/Keras loading
│   ├── predict.py                       # ArtStylePredictor and inference CLI
│   ├── explain.py                       # Grad-CAM computation and overlay
│   └── train.py                         # Level 3 training pipeline (GPU)
├── tests/
│   └── test_core.py                     # Unit tests (config, preprocessing, split)
├── Dockerfile
├── .dockerignore
├── .gitignore
└── requirements.txt
```

---

## Quick Start

### 1. Clone the repository and download model weights

```bash
git clone https://github.com/AshCrow13/clasificador-arte-cnn.git
cd clasificador-arte-cnn
```

Download the model weights from [GitHub Releases](https://github.com/AshCrow13/clasificador-arte-cnn/releases/latest) and place them inside `models/` (or set `MODEL_URL` to auto-download into `models/` on startup).
* For **Level 3** models (`resnet50v2_nivel3_final.keras` or `resnet50v2_nivel3_best.keras`), distribute and keep the `.keras` file together with its `.meta.json` metadata file (e.g. `resnet50v2_nivel3_final.keras.meta.json`; you can also use `MODEL_META_URL` or `{MODEL_URL}.meta.json`).

> **HDF5 / Keras Compatibility:** The original model was saved with TensorFlow 2.10 in binary HDF5 format under a `.keras` extension. `src/models.py` automatically detects the file header and loads it seamlessly in TensorFlow 2.15.

---

### 2. Run with Docker (Recommended)

```bash
# Build image
docker build -t clasificador-arte .

# Option A: Launch interactive Web Demo (Gradio + Grad-CAM)
docker run -p 7860:7860 -v "$(pwd)/models:/tf/proyecto/models" clasificador-arte
# Open in browser: http://127.0.0.1:7860

# Option B: Launch Jupyter Lab to inspect the notebooks
docker run -p 8888:8888 -v "$(pwd)/models:/tf/proyecto/models" clasificador-arte \
  jupyter lab --ip=0.0.0.0 --allow-root --no-browser
```

---

### 3. CLI or Local Python Usage

```bash
pip install -r requirements.txt

# Start Gradio web app
python -m app.app

# Predict an artwork and export Grad-CAM heatmap
python -m src.predict samples/Cubism/fernand-leger_chimneys-on-rooftops-1911.jpg --gradcam-out gradcam.png

# Predict a batch of samples
python -m src.predict samples/ --limit 6

# Run unit tests
python -m unittest discover -s tests -v
```

Optional environment variables: `MODEL_PATH`, `DATASET_DIR`, `WIKIART_DIR`, `GRADIO_SERVER_PORT`.

---

## Level 3 Pipeline (Upcoming GPU Retraining)

`src/` already includes the methodological improvements identified during the academic project audit for the next full-dataset training run:

1. **Artist-grouped Train / Val / Test split** (`split_dataset_by_artist`) so works by the same painter never leak across training and evaluation sets.
2. **Augmentation-free evaluation** (`create_data_generators`), applying data augmentation only to the training split.
3. **Architecture-specific preprocessing** (`preprocess_image_array` for `resnet50v2`, `mobilenetv2`, `vgg16`, and `efficientnetv2b0`).
4. **Frozen `BatchNormalization` during Fine-Tuning** (`unfreeze_for_finetuning(..., freeze_batchnorm=True)`) and automatic `.meta.json` export alongside the model.

When running with the full dataset and GPU:

```bash
python -m src.train --dataset-dir /path/to/dataset_proyecto_final --backbone resnet50v2 --epochs-base 15 --epochs-ft 20
```

---

## Author

**Omar Ignacio Castro González** — Universidad del Bío-Bío
