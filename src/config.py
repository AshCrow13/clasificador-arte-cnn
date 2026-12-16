"""Configuración centralizada y resolución de rutas del proyecto."""

import os
import urllib.error
import urllib.parse
import urllib.request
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
MODEL_CANDIDATE_FILENAMES = (
    "resnet50v2_nivel3_final.keras",
    "resnet50v2_nivel3_best.keras",
    DEFAULT_MODEL_FILENAME,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"


def _download_file(url: str, destination: Path) -> None:
    """Descarga un archivo desde una URL hacia destination de forma atómica."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(f"{destination.suffix}.part")
    try:
        with urllib.request.urlopen(url) as response, tmp_path.open("wb") as out_file:
            out_file.write(response.read())
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def resolve_model_path(explicit_path: Optional[str] = None) -> Path:
    """Resuelve la ruta del archivo de modelo priorizando argumento, env, locales y MODEL_URL."""
    if explicit_path:
        return Path(explicit_path)

    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        return Path(env_path)

    candidates = [
        *(MODELS_DIR / name for name in MODEL_CANDIDATE_FILENAMES),
        *(ROOT_DIR / name for name in MODEL_CANDIDATE_FILENAMES),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    model_url = os.environ.get("MODEL_URL")
    if model_url:
        parsed_name = Path(urllib.parse.urlparse(model_url).path).name
        filename = parsed_name or DEFAULT_MODEL_FILENAME
        target_path = MODELS_DIR / filename
        if not target_path.exists():
            _download_file(model_url, target_path)

        meta_url = os.environ.get("MODEL_META_URL") or f"{model_url}.meta.json"
        meta_path = Path(f"{target_path}.meta.json")
        if not meta_path.exists():
            try:
                _download_file(meta_url, meta_path)
            except (urllib.error.URLError, OSError):
                pass
        return target_path

    return MODELS_DIR / DEFAULT_MODEL_FILENAME


def resolve_dataset_dir(explicit_dir: Optional[str] = None) -> Path:
    """Resuelve la ruta del dataset o carpeta de muestras."""
    if explicit_dir:
        return Path(explicit_dir)

    env_dir = os.environ.get("DATASET_DIR")
    if env_dir:
        return Path(env_dir)

    return SAMPLES_DIR
