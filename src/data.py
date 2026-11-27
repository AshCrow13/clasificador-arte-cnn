"""Carga, limpieza, partición agrupada por artista y preprocesamiento de datos."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Sequence, Tuple

from src.config import BATCH_SIZE, CLASSES, IMG_SIZE, SEED, VALID_EXTENSIONS

if TYPE_CHECKING:
    import numpy as np


def extract_artist_from_filename(filename: str) -> str:
    """Extrae el identificador del artista desde nombres estilo WikiArt (<artista>_<obra>.jpg)."""
    stem = Path(filename).stem.strip()
    if "_" in stem:
        artist = stem.split("_", 1)[0].strip()
        if artist:
            return artist
    return stem or "unknown"


def clean_corrupt_images(
    directory: str | Path,
    dry_run: bool = True,
    extensions: Sequence[str] = VALID_EXTENSIONS,
) -> Tuple[int, int]:
    """Escanea un directorio buscando imágenes ilegibles y las elimina si dry_run=False."""
    import cv2

    checked = 0
    corrupt = 0
    valid_ext = tuple(ext.lower() for ext in extensions)

    for root, _, files in os.walk(directory):
        for file_name in sorted(files):
            if not file_name.lower().endswith(valid_ext):
                continue
            file_path = os.path.join(root, file_name)
            checked += 1
            try:
                img = cv2.imread(file_path)
                is_bad = img is None
            except Exception:
                is_bad = True

            if is_bad:
                corrupt += 1
                if not dry_run:
                    os.remove(file_path)

    return checked, corrupt


def build_dataset_dataframe(
    dataset_dir: str | Path,
    classes: Sequence[str] = CLASSES,
    extensions: Sequence[str] = VALID_EXTENSIONS,
):
    """Construye un DataFrame con rutas, etiqueta, índice de clase y artista."""
    import pandas as pd

    root = Path(dataset_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"El directorio del dataset no existe: {root}")

    valid_ext = tuple(ext.lower() for ext in extensions)
    rows = []
    for class_idx, label in enumerate(classes):
        class_dir = root / label
        if not class_dir.is_dir():
            continue
        for file_path in sorted(class_dir.iterdir()):
            if file_path.is_file() and file_path.name.lower().endswith(valid_ext):
                rows.append(
                    {
                        "filepath": str(file_path),
                        "label": label,
                        "class_idx": class_idx,
                        "artist": extract_artist_from_filename(file_path.name),
                    }
                )

    return pd.DataFrame(rows, columns=["filepath", "label", "class_idx", "artist"])


def _group_stratified_split(df, test_fraction: float, seed: int):
    """Divide un DataFrame intentando agrupar por artista y estratificar por etiqueta."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit, train_test_split

    if df.empty:
        return df.copy(), df.copy()

    n_samples = len(df)
    n_groups = df["artist"].nunique()
    n_splits = max(2, int(round(1.0 / max(test_fraction, 1e-6))))

    # StratifiedGroupKFold requiere al menos tantos grupos como splits
    if n_groups >= n_splits and n_samples >= n_splits:
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            best_train_idx = None
            best_eval_idx = None
            best_diff = float("inf")
            for tr_idx, ev_idx in sgkf.split(df, df["label"], groups=df["artist"]):
                ratio = len(ev_idx) / n_samples
                diff = abs(ratio - test_fraction)
                if diff < best_diff:
                    best_diff = diff
                    best_train_idx = tr_idx
                    best_eval_idx = ev_idx
            if best_train_idx is not None and len(best_train_idx) > 0 and len(best_eval_idx) > 0:
                return (
                    df.iloc[best_train_idx].reset_index(drop=True),
                    df.iloc[best_eval_idx].reset_index(drop=True),
                )
        except Exception:
            pass

    # Fallback estratificado estándar si no hay suficientes artistas por clase
    n_classes = df["label"].nunique()
    if n_samples >= max(4, n_classes * 2) and df["label"].value_counts().min() >= 2:
        try:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
            tr_idx, ev_idx = next(sss.split(df, df["label"]))
            return (
                df.iloc[tr_idx].reset_index(drop=True),
                df.iloc[ev_idx].reset_index(drop=True),
            )
        except Exception:
            pass

    tr_df, ev_df = train_test_split(df, test_size=test_fraction, random_state=seed, shuffle=True)
    return tr_df.reset_index(drop=True), ev_df.reset_index(drop=True)


def split_dataset_by_artist(
    df,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
):
    """Divide el dataset en Train, Validation y Test agrupando por artista para evitar data leakage."""
    if not (0.0 < val_size < 1.0) or not (0.0 < test_size < 1.0):
        raise ValueError("val_size y test_size deben estar en (0, 1).")
    if val_size + test_size >= 1.0:
        raise ValueError("La suma de val_size y test_size debe ser menor que 1.0.")

    train_val_df, test_df = _group_stratified_split(df, test_fraction=test_size, seed=seed)
    relative_val = val_size / (1.0 - test_size)
    train_df, val_df = _group_stratified_split(
        train_val_df, test_fraction=relative_val, seed=seed + 1
    )
    return train_df, val_df, test_df


def preprocess_image_array(
    img_rgb: np.ndarray,
    preprocess_mode: str = "legacy_rescale",
) -> np.ndarray:
    """Preprocesa un array RGB (0-255) según la arquitectura o el modo heredado."""
    import numpy as np

    mode = preprocess_mode.lower().strip()
    arr = img_rgb.astype(np.float32)

    if mode == "legacy_rescale":
        return arr / 255.0
    if mode in ("resnet50v2", "mobilenetv2"):
        return (arr / 127.5) - 1.0
    if mode == "vgg16":
        vgg16_bgr_mean = np.array([103.939, 116.779, 123.68], dtype=np.float32)
        bgr = arr[..., ::-1].copy()
        bgr -= vgg16_bgr_mean
        return bgr
    if mode == "efficientnetv2b0":
        return arr

    raise ValueError(
        f"Modo de preprocesamiento no soportado: '{preprocess_mode}'. "
        "Usa 'legacy_rescale', 'resnet50v2', 'mobilenetv2', 'vgg16' o 'efficientnetv2b0'."
    )


def get_preprocessing_function(preprocess_mode: str) -> Callable[[np.ndarray], np.ndarray]:
    """Devuelve una función de preprocesamiento compatible con ImageDataGenerator."""
    def _fn(img_rgb: np.ndarray) -> np.ndarray:
        return preprocess_image_array(img_rgb, preprocess_mode=preprocess_mode)

    return _fn


def create_data_generators(
    train_df,
    val_df,
    test_df=None,
    preprocess_mode: str = "resnet50v2",
    img_size: int = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    classes: Sequence[str] = CLASSES,
    seed: int = SEED,
):
    """Crea generadores Train (con augmentation) y Val/Test (sin augmentation)."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    prep_fn = get_preprocessing_function(preprocess_mode)

    train_datagen = ImageDataGenerator(
        preprocessing_function=prep_fn,
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    eval_datagen = ImageDataGenerator(preprocessing_function=prep_fn)

    class_list = list(classes)
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="filepath",
        y_col="label",
        classes=class_list,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=seed,
    )
    val_generator = eval_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col="filepath",
        y_col="label",
        classes=class_list,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    test_generator = None
    if test_df is not None and not test_df.empty:
        test_generator = eval_datagen.flow_from_dataframe(
            dataframe=test_df,
            x_col="filepath",
            y_col="label",
            classes=class_list,
            target_size=(img_size, img_size),
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=False,
        )

    return train_generator, val_generator, test_generator


def compute_balanced_class_weights(y_indices: Sequence[int]) -> Dict[int, float]:
    """Calcula pesos balanceados por clase como diccionario {idx: peso}."""
    import numpy as np
    from sklearn.utils import class_weight

    y_arr = np.asarray(y_indices)
    unique_classes = np.unique(y_arr)
    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_arr,
    )
    return {int(cls_idx): float(w) for cls_idx, w in zip(unique_classes, weights)}
