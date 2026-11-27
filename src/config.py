"""Configuración centralizada y resolución de rutas del proyecto."""

import os
from pathlib import Path
from typing import Optional

CLASSES = [
    "Abstract_Expressionism",
    "Cubism",
    "Impressionism",
    "Pop_Art",
    "Realism",
    "Ukiyo_e",
]

CLASS_LABELS_ES = {
    "Abstract_Expressionism": "Expresionismo Abstracto",
    "Cubism": "Cubismo",
    "Impressionism": "Impresionismo",
    "Pop_Art": "Arte Pop",
    "Realism": "Realismo",
    "Ukiyo_e": "Ukiyo-e",
}

IMG_SIZE = 224
BATCH_SIZE = 64
SEED = 42
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

SUPPORTED_BACKBONES = (
    "resnet50v2",
    "mobilenetv2",
    "vgg16",
    "efficientnetv2b0",
)

DEFAULT_MODEL_FILENAME = "temp_resnet50_finetuned.keras"

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"


def resolve_model_path(explicit_path: Optional[str] = None) -> Path:
    """Resuelve la ruta del archivo de modelo priorizando argumento, env y ubicaciones locales."""
    if explicit_path:
        return Path(explicit_path)

    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        return Path(env_path)

    candidates = [
        MODELS_DIR / DEFAULT_MODEL_FILENAME,
        ROOT_DIR / DEFAULT_MODEL_FILENAME,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return MODELS_DIR / DEFAULT_MODEL_FILENAME


def resolve_dataset_dir(explicit_dir: Optional[str] = None) -> Path:
    """Resuelve la ruta del dataset o carpeta de muestras."""
    if explicit_dir:
        return Path(explicit_dir)

    env_dir = os.environ.get("DATASET_DIR")
    if env_dir:
        return Path(env_dir)

    return SAMPLES_DIR
