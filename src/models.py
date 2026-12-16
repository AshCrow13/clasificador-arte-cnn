"""Construcción, fine-tuning y carga compatible de modelos CNN."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

from src.config import CLASSES, IMG_SIZE

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def is_hdf5_file(filepath: str | Path) -> bool:
    """Detecta si un archivo de modelo usa formato binario HDF5 mediante su cabecera."""
    path = Path(filepath)
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        header = fh.read(len(HDF5_MAGIC))
    return header == HDF5_MAGIC


def get_backbone(name: str, input_shape: Tuple[int, int, int] = (IMG_SIZE, IMG_SIZE, 3)):
    """Instancia el backbone preentrenado en ImageNet sin la cabeza de clasificación."""
    from tensorflow.keras.applications import (
        EfficientNetV2B0,
        MobileNetV2,
        ResNet50V2,
        VGG16,
    )

    key = name.lower().strip()
    if key in ("resnet50v2", "resnet50"):
        return ResNet50V2(weights="imagenet", include_top=False, input_shape=input_shape)
    if key in ("mobilenetv2", "mobilenet"):
        return MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    if key == "vgg16":
        return VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
    if key in ("efficientnetv2b0", "efficientnetv2"):
        return EfficientNetV2B0(weights="imagenet", include_top=False, input_shape=input_shape)

    raise ValueError(
        f"Backbone '{name}' no soportado. Opciones: resnet50v2, mobilenetv2, vgg16, efficientnetv2b0."
    )


def build_model(
    backbone_name: str,
    num_classes: int = len(CLASSES),
    img_size: int = IMG_SIZE,
    dropout_rate: float = 0.5,
    l2_reg: float = 0.01,
    learning_rate: float = 1e-3,
):
    """Construye un clasificador con Transfer Learning y base inicialmente congelada."""
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.regularizers import l2

    base_model = get_backbone(backbone_name, input_shape=(img_size, img_size, 3))
    base_model.trainable = False

    model = Sequential(
        [
            base_model,
            GlobalAveragePooling2D(name="global_average_pooling2d"),
            Dropout(dropout_rate, name="head_dropout_1"),
            Dense(
                256,
                activation="relu",
                kernel_regularizer=l2(l2_reg),
                name="head_dense",
            ),
            Dropout(dropout_rate / 2.0, name="head_dropout_2"),
            Dense(num_classes, activation="softmax", name="predictions"),
        ],
        name=f"art_classifier_{backbone_name.lower()}",
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_finetuning(
    model,
    base_model,
    unfreeze_ratio: float = 0.2,
    learning_rate: float = 1e-5,
    freeze_batchnorm: bool = True,
):
    """Descongela las últimas capas del backbone manteniendo BatchNormalization congelado."""
    from tensorflow.keras.layers import BatchNormalization
    from tensorflow.keras.optimizers import Adam

    if not (0.0 < unfreeze_ratio <= 1.0):
        raise ValueError("unfreeze_ratio debe estar en (0, 1].")

    base_model.trainable = True
    freeze_until = int(len(base_model.layers) * (1.0 - unfreeze_ratio))

    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until:
            layer.trainable = False
        elif freeze_batchnorm and isinstance(layer, BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_trained_model(model_path: str | Path):
    """Carga modelos .keras tanto en formato zip moderno como HDF5 legado de TF 2.10."""
    import tensorflow as tf

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo de modelo: '{path}'. "
            "Descarga 'temp_resnet50_finetuned.keras' y colócalo en 'models/' o define MODEL_PATH."
        )

    if is_hdf5_file(path):
        try:
            from tensorflow.keras.saving.legacy import hdf5_format

            return hdf5_format.load_model_from_hdf5(str(path), compile=False)
        except Exception:
            import h5py

            with h5py.File(str(path), "r") as h5f:
                return tf.keras.models.load_model(h5f, compile=False)

    return tf.keras.models.load_model(str(path), compile=False)


def get_metadata_path(model_path: str | Path) -> Path:
    """Devuelve la ruta esperada del archivo de metadatos JSON asociado a un modelo."""
    return Path(f"{model_path}.meta.json")


def load_model_metadata(model_path: str | Path) -> Dict[str, Any]:
    """Lee metadatos del modelo o retorna valores por defecto compatibles con el modelo legado."""
    defaults: Dict[str, Any] = {
        "classes": list(CLASSES),
        "img_size": IMG_SIZE,
        "preprocess_mode": "legacy_rescale",
        "backbone": "resnet50v2",
    }
    meta_path = get_metadata_path(model_path)
    if not meta_path.is_file():
        warnings.warn(
            f"No se encontró archivo de metadatos '{meta_path}'; "
            "usando fallback 'legacy_rescale'.",
            UserWarning,
            stacklevel=2,
        )
        return defaults

    with meta_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    merged = {**defaults, **data}
    return merged


def save_model_metadata(model_path: str | Path, metadata: Dict[str, Any]) -> Path:
    """Guarda los metadatos de preprocesamiento, clases y métricas junto al modelo."""
    meta_path = get_metadata_path(model_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
    return meta_path
