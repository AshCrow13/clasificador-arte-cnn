# Clasificador de Estilos Artísticos con Deep Learning

Este repositorio contiene el código fuente y los recursos para el proyecto semestral de la asignatura **Introducción a Machine Learning y Deep Learning**. El objetivo del software es clasificar automáticamente obras de arte en 6 estilos distintos utilizando Redes Neuronales Convolucionales (CNN) y técnicas de *Transfer Learning*.

## Descripción del Proyecto

El sistema utiliza la arquitectura **ResNet50V2** pre-entrenada en ImageNet para extraer características visuales complejas y clasificar imágenes en los siguientes movimientos artísticos:
* Expresionismo Abstracto (`Abstract_Expressionism`)
* Cubismo (`Cubism`)
* Impresionismo (`Impressionism`)
* Arte Pop (`Pop_Art`)
* Realismo (`Realism`)
* Ukiyo-e (`Ukiyo_e`)

El proyecto implementa un flujo completo de Deep Learning, incluyendo limpieza de datos, *data augmentation*, partición Train/Validation (80/20), balanceo mediante pesos de clase (`class_weight`), ajuste fino (*Fine-Tuning*) e inferencia.

## Instalación y Ejecución (Método Docker)

Este proyecto está encapsulado con Docker para garantizar su ejecución en cualquier entorno sin problemas de dependencias, cumpliendo con los estándares de reproducibilidad.

### Requisitos previos
* [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado y ejecutándose.
* Git.

### Pasos para ejecutar

1. **Clonar el repositorio:**
   Abre tu terminal y ejecuta:
   ```bash
   git clone https://github.com/AshCrow13/clasificador-arte-cnn.git
   cd clasificador-arte-cnn
   ```

2. **Configuración del Modelo Pre-entrenado:**
   * Si el archivo `.keras` (pesos del modelo) **NO** aparece en la lista de archivos (debido a limitaciones de tamaño de GitHub), descárgalo desde el enlace de Drive y colócalo en la carpeta raíz de este proyecto.
   * Nombre esperado del archivo: `temp_resnet50_finetuned.keras`.
   ```bash
   https://drive.google.com/drive/folders/1sGTRPdyV3Zd_NfSsiPML_idFO7p0NP1J?usp=sharing
   ```

3. **Construir la imagen de Docker:**
   En la terminal, dentro de la carpeta del proyecto:
   ```bash
   docker build -t clasificador-arte .
   ```

4. **Ejecutar el contenedor:**
   ```bash
   docker run -p 8888:8888 clasificador-arte
   ```

5. **Acceder al entorno:**
   Una vez que el contenedor arranque, verás en la terminal un enlace similar a:
   `http://127.0.0.1:8888/lab?token=...`
   
   Copia y pega ese enlace en tu navegador web. Se abrirá Jupyter Lab con todos los archivos del proyecto listos para usar.

## Estructura del Repositorio

### Archivos Principales (Solución Final)
* **`tratamiento1.py`**: Script auxiliar para extraer y copiar desde WikiArt las 6 clases seleccionadas hacia `Dataset/dataset_proyecto_final/`.
* **`01proyecto_trata_datos.ipynb`**: Definición de limpieza de imágenes corruptas y configuración inicial de generadores (80/20).
* **`02data_generators.ipynb`**: Configuración de los generadores de datos (Train/Validation 80/20), visualización de muestras y mapeo de clases.
* **`06Proyecto_Final_Ordenado.ipynb`**: **SCRIPT PRINCIPAL (FINAL)**. Compara `MobileNetV2`, `VGG16` y `ResNet50V2`, aplica *Fine-Tuning* al modelo ganador (`ResNet50V2`, alcanzando **72.15%** de precisión en validación) y lo contrasta con modelos híbridos (`SVM` y `RandomForest`).
* **`07Script_inferencia.ipynb`**: Carga el modelo entrenado (`temp_resnet50_finetuned.keras`) y define `predecir_estilo()` y `predecir_carpeta()` para clasificar imágenes individuales o lotes completos.

### Archivos de Experimentación e Investigación (Historial)
* **`03entrenamiento_modelo.ipynb`**: **Iteración inicial con Transfer Learning**. Entrenamiento de la cabeza clasificadora sobre `ResNet50V2` congelada con `class_weight` (~70% de precisión en validación).
* **`04Proyecto_Final.ipynb`**: **Iteración con Fine-Tuning y Regularización**. Entrenamiento en dos etapas sobre `ResNet50V2` con `Dropout`, regularización `L2` y prueba exploratoria con `RandomForest`.
* **`05Proyecto_Final_investigativo.ipynb`**: **Prototipo multi-arquitectura**. Experimento comparativo con `MobileNetV2`, `VGG16`, `ResNet50V2` y clasificadores híbridos que sirvió de base para la versión ordenada (`06`).

### Otros Archivos y Variables de Entorno
* **`Dataset/dataset_proyecto_final/`**: 23 imágenes de muestra organizadas en las 6 subcarpetas de estilo para validar el flujo e inferencia sin descargar el dataset completo.
* **`Dockerfile`**: Imagen fijada en `tensorflow/tensorflow:2.15.0-jupyter` (TensorFlow 2.15 / Keras 2) para asegurar compatibilidad con `ImageDataGenerator` y `.keras`.
* **`requirements.txt`**: Dependencias del proyecto con versiones acotadas (incluyendo `opencv-python-headless`).
* **Variables de entorno opcionales:** `DATASET_DIR`, `INFERENCE_DIR`, `MODEL_PATH` y `WIKIART_DIR` (por defecto usan rutas relativas al repositorio).

## Cómo probar el modelo (Inferencia)

1. Abre el entorno Jupyter a través del enlace generado por Docker.
2. Abre el archivo `07Script_inferencia.ipynb`.
3. Ejecuta las celdas de carga de librerías, configuración y carga del modelo.
4. Utiliza `predecir_estilo()` con una imagen individual o `predecir_carpeta()` para analizar todas las muestras:
   ```python
   # Ejemplo de uso dentro del notebook
   predecir_estilo('./Dataset/dataset_proyecto_final/Cubism/fernand-leger_chimneys-on-rooftops-1911.jpg')
   ```

## Tecnologías Utilizadas
* **Lenguaje:** Python 3 (entorno Docker con imagen `tensorflow/tensorflow:2.15.0-jupyter`)
* **Framework Deep Learning:** TensorFlow 2.15 / Keras 2
* **Arquitectura Base:** ResNet50V2 (Transfer Learning + Fine-Tuning)
* **Contenerización:** Docker

## Autor
**Omar Ignacio Castro González** Universidad del Bío-Bío  
Asignatura: Introducción a Machine Learning y Deep Learning
