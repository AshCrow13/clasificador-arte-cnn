# Clasificador de Estilos Artísticos con CNN & Grad-CAM

**Idioma / Language:** **Español** | [English](README.en.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%20%2F%20Keras%202-FF6F00)
![Gradio](https://img.shields.io/badge/Demo-Gradio-orange)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)

Sistema de clasificación automática de obras de arte en **6 movimientos artísticos** mediante Redes Neuronales Convolucionales (*Transfer Learning* + *Fine-Tuning* con **ResNet50V2**), explicabilidad visual con **Grad-CAM**, interfaz web interactiva en **Gradio** e inferencia desde línea de comandos.

---

## Movimientos Artísticos Soportados

* **Expresionismo Abstracto** (`Abstract_Expressionism`)
* **Cubismo** (`Cubism`)
* **Impresionismo** (`Impressionism`)
* **Arte Pop** (`Pop_Art`)
* **Realismo** (`Realism`)
* **Ukiyo-e** (`Ukiyo_e`)

---

## Resultados y Experimentación

El modelo final fue entrenado sobre un subconjunto filtrado de **WikiArt** (**12,274 imágenes**, partición 80/20 con `class_weight='balanced'` para compensar clases minoritarias).

### Comparativa de Modelos (Validación: 2,452 imágenes)

| Modelo | Etapa | Accuracy | Tiempo (s) |
| :--- | :--- | :---: | :---: |
| **`ResNet50V2` (Fine-Tuned)** | **2. Optimización** | **72.15%** | 5062.47 |
| `Híbrido SVM (RBF)` + `ResNet50V2 FT` | 3. Híbrido | 70.60% | 87.42 |
| `Híbrido RandomForest` + `ResNet50V2 FT` | 3. Híbrido | 69.62% | 37.63 |
| `ResNet50V2` Base (Congelada) | 1. Selección | 66.27% | 5446.83 |
| `MobileNetV2` Base (Congelada) | 1. Selección | 63.74% | 4083.92 |
| `VGG16` Base (Congelada) | 1. Selección | 53.83% | 5417.27 |

### Métricas por Estilo (`ResNet50V2 Fine-Tuned`)

| Estilo | Precision | Recall | F1-Score | Soporte |
| :--- | :---: | :---: | :---: | :---: |
| `Abstract_Expressionism` | 0.73 | 0.67 | 0.70 | 500 |
| `Cubism` | 0.78 | 0.77 | 0.77 | 440 |
| `Impressionism` | 0.71 | 0.73 | 0.72 | 485 |
| `Pop_Art` | 0.58 | 0.68 | 0.63 | 296 |
| `Realism` | 0.70 | 0.70 | 0.70 | 498 |
| `Ukiyo_e` | 0.82 | 0.79 | 0.80 | 233 |

<p align="center">
  <img src="assets/model_comparison.png" alt="Comparativa Final de Modelos" width="760"/>
</p>

<p align="center">
  <img src="assets/training_curves_finetuned.png" alt="Curvas de Entrenamiento Fine-Tuning" width="760"/>
</p>

<p align="center">
  <img src="assets/confusion_matrix_finetuned.png" alt="Matriz de Confusión Fine-Tuned" width="580"/>
</p>

> El detalle completo de la progresión experimental y las lecciones aprendidas se encuentra en [`notebooks/01_experimentos_y_analisis.ipynb`](notebooks/01_experimentos_y_analisis.ipynb).

---

## Estructura del Repositorio

```text
clasificador-arte-cnn/
├── app/
│   └── app.py                           # Interfaz web interactiva con Gradio + Grad-CAM
├── assets/                              # Gráficas reales exportadas de la experimentación
├── models/                              # Pesos .keras (ignorados en Git; descargar aparte)
├── notebooks/
│   ├── 01_experimentos_y_analisis.ipynb # Síntesis ordenada de resultados y métricas
│   └── 02_demo_inferencia.ipynb         # Demo de inferencia y mapas Grad-CAM
├── samples/                             # 23 obras de muestra organizadas en 6 estilos
├── scripts/
│   └── filter_wikiart.py                # Utilidad CLI para filtrar estilos desde WikiArt
├── src/
│   ├── config.py                        # Clases, constantes y resolución de rutas
│   ├── data.py                          # Limpieza, split por artista y preprocesamiento
│   ├── models.py                        # Factory de modelos, fine-tuning y carga HDF5/Keras
│   ├── predict.py                       # ArtStylePredictor y CLI de inferencia
│   ├── explain.py                       # Cálculo y superposición de Grad-CAM
│   └── train.py                         # Pipeline de entrenamiento Nivel 3 (GPU)
├── tests/
│   └── test_core.py                     # Tests unitarios (config, preprocesamiento, split)
├── Dockerfile
├── .dockerignore
├── .gitignore
└── requirements.txt
```

---

## Inicio Rápido

### 1. Clonar el repositorio y descargar los pesos del modelo

```bash
git clone https://github.com/AshCrow13/clasificador-arte-cnn.git
cd clasificador-arte-cnn
```

Descarga los pesos del modelo desde [GitHub Releases](https://github.com/AshCrow13/clasificador-arte-cnn/releases/latest) y colócalos dentro de la carpeta `models/` (o configura `MODEL_URL` para descarga automática en `models/` al iniciar).
* Para modelos **Nivel 3** (`resnet50v2_nivel3_final.keras` o `resnet50v2_nivel3_best.keras`), distribuye y conserva juntos el archivo `.keras` y su archivo de metadatos `.meta.json` (por ejemplo, `resnet50v2_nivel3_final.keras.meta.json`; también puedes usar `MODEL_META_URL` o `{MODEL_URL}.meta.json`).

> **Compatibilidad HDF5 / Keras:** El modelo original fue guardado con TensorFlow 2.10 en formato binario HDF5 bajo extensión `.keras`. `src/models.py` detecta automáticamente la cabecera del archivo y lo carga de forma transparente en TensorFlow 2.15.

---

### 2. Ejecutar con Docker (Recomendado)

```bash
# Construir imagen
docker build -t clasificador-arte .

# Opción A: Iniciar Demo Web interactiva (Gradio + Grad-CAM)
docker run -p 7860:7860 -v "$(pwd)/models:/tf/proyecto/models" clasificador-arte
# Abrir en el navegador: http://127.0.0.1:7860

# Opción B: Iniciar Jupyter Lab para revisar los notebooks
docker run -p 8888:8888 -v "$(pwd)/models:/tf/proyecto/models" clasificador-arte \
  jupyter lab --ip=0.0.0.0 --allow-root --no-browser
```

---

### 3. Uso desde Línea de Comandos (CLI) o Python local

```bash
pip install -r requirements.txt

# Iniciar app web Gradio
python -m app.app

# Predecir una obra y exportar mapa Grad-CAM
python -m src.predict samples/Cubism/fernand-leger_chimneys-on-rooftops-1911.jpg --gradcam-out gradcam.png

# Predecir lote de muestras
python -m src.predict samples/ --limit 6

# Ejecutar tests unitarios
python -m unittest discover -s tests -v
```

Variables de entorno opcionales: `MODEL_PATH`, `DATASET_DIR`, `WIKIART_DIR`, `GRADIO_SERVER_PORT`.

---

## Pipeline Nivel 3 (Próximo Reentrenamiento en GPU)

El código en `src/` ya incorpora las mejoras metodológicas identificadas tras la auditoría del proyecto académico para cuando se ejecute un nuevo ciclo de entrenamiento sobre el dataset completo:

1. **Partición Train / Val / Test agrupada por artista** (`split_dataset_by_artist`) para evitar que distintas obras de un mismo pintor aparezcan en entrenamiento y evaluación.
2. **Evaluación libre de Data Augmentation** (`create_data_generators`), aplicando transformaciones únicamente al conjunto de entrenamiento.
3. **Preprocesamiento específico por arquitectura** (`preprocess_image_array` para `resnet50v2`, `mobilenetv2`, `vgg16` y `efficientnetv2b0`).
4. **Congelado de `BatchNormalization` durante el Fine-Tuning** (`unfreeze_for_finetuning(..., freeze_batchnorm=True)`) y guardado automático de metadatos `.meta.json` junto al modelo.

Cuando dispongas del dataset completo y GPU:

```bash
python -m src.train --dataset-dir /ruta/a/dataset_proyecto_final --backbone resnet50v2 --epochs-base 15 --epochs-ft 20
```

---

## Autor

**Omar Ignacio Castro González** — Universidad del Bío-Bío
