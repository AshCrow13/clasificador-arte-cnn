"""Inferencia individual, por lotes y CLI para clasificación de estilos artísticos."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    CLASS_LABELS_ES,
    CLASSES,
    IMG_SIZE,
    VALID_EXTENSIONS,
    resolve_model_path,
)
from src.data import preprocess_image_array
from src.models import load_model_metadata, load_trained_model


class ArtStylePredictor:
    """Encapsula carga de modelo, preprocesamiento coherente e inferencia."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        model=None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model_path = resolve_model_path(str(model_path) if model_path else None)
        self.metadata = (
            metadata if metadata is not None else load_model_metadata(self.model_path)
        )
        self.classes: List[str] = list(self.metadata.get("classes", CLASSES))
        self.img_size: int = int(self.metadata.get("img_size", IMG_SIZE))
        self.preprocess_mode: str = str(
            self.metadata.get("preprocess_mode", "legacy_rescale")
        )
        self._model = model

    @property
    def model(self):
        if self._model is None:
            self._model = load_trained_model(self.model_path)
        return self._model

    def preprocess_rgb(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Redimensiona una imagen RGB y la prepara como batch (1, H, W, 3)."""
        import cv2

        if img_rgb.ndim == 2:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        elif img_rgb.ndim == 3 and img_rgb.shape[2] == 1:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        elif img_rgb.ndim == 3 and img_rgb.shape[2] == 4:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)

        if img_rgb.shape[:2] != (self.img_size, self.img_size):
            resized_rgb = cv2.resize(img_rgb, (self.img_size, self.img_size))
        else:
            resized_rgb = img_rgb

        processed = preprocess_image_array(resized_rgb, preprocess_mode=self.preprocess_mode)
        img_batch = np.expand_dims(processed, axis=0)
        return resized_rgb, img_batch

    def format_prediction(self, preds: np.ndarray) -> Dict[str, Any]:
        """Formatea un vector de probabilidades en el diccionario estándar de salida."""
        preds_1d = np.asarray(preds, dtype=np.float32).reshape(-1)
        top_idx = int(np.argmax(preds_1d))
        style = self.classes[top_idx]
        confidence = float(preds_1d[top_idx] * 100.0)

        ordered_indices = np.argsort(preds_1d)[::-1]
        probabilities = {
            self.classes[i]: float(preds_1d[i] * 100.0) for i in ordered_indices
        }
        probabilities_es = {
            CLASS_LABELS_ES.get(self.classes[i], self.classes[i]): float(preds_1d[i] * 100.0)
            for i in ordered_indices
        }

        return {
            "style": style,
            "style_es": CLASS_LABELS_ES.get(style, style),
            "confidence": confidence,
            "class_index": top_idx,
            "probabilities": probabilities,
            "probabilities_es": probabilities_es,
        }

    def predict_array(self, img_rgb: np.ndarray) -> Dict[str, Any]:
        """Predice el estilo artístico a partir de un array RGB."""
        _, img_batch = self.preprocess_rgb(img_rgb)
        preds = np.asarray(self.model.predict(img_batch, verbose=0))[0]
        return self.format_prediction(preds)

    def predict_image(self, image_path: str | Path) -> Dict[str, Any]:
        """Carga una imagen desde disco en RGB y devuelve la predicción."""
        import cv2

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"No se encontró la imagen: '{path}'")

        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            raise ValueError(f"No se pudo leer la imagen (corrupta o formato inválido): '{path}'")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        result = self.predict_array(img_rgb)
        result["filepath"] = str(path)
        return result

    def predict_directory(
        self,
        directory: str | Path,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Ejecuta inferencia recursiva ordenada sobre las imágenes válidas de un directorio."""
        root_dir = Path(directory)
        if not root_dir.is_dir():
            raise NotADirectoryError(f"La carpeta no existe: '{root_dir}'")

        filepaths: List[Path] = []
        for walk_root, _, files in os.walk(root_dir):
            for name in sorted(files):
                if name.lower().endswith(VALID_EXTENSIONS):
                    filepaths.append(Path(walk_root) / name)

        filepaths.sort()
        if limit is not None:
            filepaths = filepaths[:limit]

        return [self.predict_image(fp) for fp in filepaths]


def predecir_estilo(
    ruta_imagen: str | Path,
    model_path: Optional[str | Path] = None,
    mostrar: bool = False,
) -> Dict[str, Any]:
    """Función auxiliar de alto nivel para notebooks y scripts."""
    predictor = ArtStylePredictor(model_path=model_path)
    result = predictor.predict_image(ruta_imagen)

    if mostrar:
        import cv2
        import matplotlib.pyplot as plt

        img_bgr = cv2.imread(str(ruta_imagen))
        if img_bgr is None:
            raise FileNotFoundError(f"No se pudo leer la imagen: {ruta_imagen}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(7, 5))
        plt.imshow(img_rgb)
        plt.axis("off")
        color = "green" if result["confidence"] > 70 else "orange"
        plt.title(
            f"Predicción: {result['style_es']} ({result['style']})\n"
            f"Confianza: {result['confidence']:.2f}%",
            color=color,
            fontsize=13,
            fontweight="bold",
        )
        plt.show()

    return result


def predecir_carpeta(
    carpeta: str | Path,
    model_path: Optional[str | Path] = None,
    limite: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Ejecuta inferencia sobre todas las imágenes de una carpeta (incluye subcarpetas)."""
    predictor = ArtStylePredictor(model_path=model_path)
    return predictor.predict_directory(carpeta, limit=limite)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clasificador de estilos artísticos mediante CNN (ResNet50V2)."
    )
    parser.add_argument(
        "target",
        help="Ruta a una imagen o carpeta con imágenes para clasificar.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ruta opcional al archivo .keras del modelo.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Máximo de imágenes a procesar si target es una carpeta.",
    )
    parser.add_argument(
        "--gradcam-out",
        default=None,
        help="Ruta opcional para guardar la superposición Grad-CAM (solo imagen individual).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime la salida en formato JSON.",
    )
    args = parser.parse_args()

    predictor = ArtStylePredictor(model_path=args.model)
    target_path = Path(args.target)

    if target_path.is_dir():
        results = predictor.predict_directory(target_path, limit=args.limit)
        if args.json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            for item in results:
                print(
                    f"{item['filepath']} -> {item['style']} "
                    f"({item['confidence']:.2f}%)"
                )
        return

    result = predictor.predict_image(target_path)
    if args.gradcam_out:
        import cv2
        from src.explain import explain_image

        img_bgr = cv2.imread(str(target_path))
        if img_bgr is None:
            raise FileNotFoundError(f"No se pudo leer la imagen: {target_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        _, _, overlay_rgb = explain_image(predictor, img_rgb)
        out_path = Path(args.gradcam_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
        result["gradcam_out"] = str(out_path)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Imagen: {result['filepath']}")
        print(f"Estilo predicho: {result['style_es']} ({result['style']}) - {result['confidence']:.2f}%")
        for cls_name, prob in result["probabilities"].items():
            print(f"  {cls_name:<24}: {prob:.2f}%")


if __name__ == "__main__":
    main()
