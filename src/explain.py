"""Explicabilidad visual mediante Grad-CAM sobre el backbone convolucional."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np


def _find_last_conv_layer_name(functional_model) -> str:
    """Encuentra el nombre de la última capa con activaciones 4D dentro de un modelo."""
    for layer in reversed(functional_model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if isinstance(output_shape, tuple) and len(output_shape) == 4:
            return layer.name
    raise ValueError("No se encontró ninguna capa convolucional 4D para Grad-CAM.")


def _compute_gradcam_with_preds(
    model,
    img_batch: np.ndarray,
    class_index: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula mapa Grad-CAM normalizado en [0, 1] y predicciones en una sola pasada."""
    import tensorflow as tf

    img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    # Caso 1: Sequential con backbone Functional en la capa 0 (arquitectura del proyecto)
    if len(model.layers) > 1 and isinstance(model.layers[0], tf.keras.Model):
        base_model = model.layers[0]
        head_layers = model.layers[1:]

        with tf.GradientTape() as tape:
            conv_outputs = base_model(img_tensor, training=False)
            tape.watch(conv_outputs)
            x = conv_outputs
            for layer in head_layers:
                x = layer(x, training=False)
            preds = x

            target_idx = int(tf.argmax(preds[0])) if class_index is None else int(class_index)
            target_score = preds[:, target_idx]

        grads = tape.gradient(target_score, conv_outputs)
    else:
        # Caso 2: Modelo Functional plano
        last_conv_name = _find_last_conv_layer_name(model)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor, training=False)
            tape.watch(conv_outputs)
            target_idx = int(tf.argmax(preds[0])) if class_index is None else int(class_index)
            target_score = preds[:, target_idx]

        grads = tape.gradient(target_score, conv_outputs)

    if grads is None:
        raise RuntimeError("No se pudieron calcular gradientes para Grad-CAM.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + 1e-8)
    return heatmap.numpy(), preds[0].numpy()


def compute_gradcam_heatmap(
    model,
    img_batch: np.ndarray,
    class_index: Optional[int] = None,
) -> np.ndarray:
    """Calcula el mapa de calor Grad-CAM normalizado en [0, 1] para un batch (1, H, W, 3)."""
    heatmap, _ = _compute_gradcam_with_preds(model, img_batch, class_index=class_index)
    return heatmap


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Normaliza imágenes en escala de grises (2D) o RGBA (4 canales) a RGB uint8."""
    import cv2
    import numpy as np

    arr = np.uint8(np.clip(img, 0, 255))
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    return arr


def overlay_gradcam(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Superpone un mapa de calor Grad-CAM sobre la imagen original (RGB, RGBA o gris)."""
    import cv2
    import numpy as np

    base_uint8 = _ensure_rgb_uint8(img_rgb)
    height, width = base_uint8.shape[:2]
    heatmap_resized = cv2.resize(heatmap.astype(np.float32), (width, height))
    heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    return cv2.addWeighted(base_uint8, 1.0 - alpha, heatmap_rgb, alpha, 0)


def explain_image(
    predictor,
    img_rgb: np.ndarray,
    alpha: float = 0.45,
    class_index: Optional[int] = None,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Ejecuta predicción + Grad-CAM en una sola pasada y retorna (predicción, heatmap, overlay)."""
    _, img_batch = predictor.preprocess_rgb(img_rgb)
    heatmap, preds = _compute_gradcam_with_preds(
        predictor.model, img_batch, class_index=class_index
    )
    prediction = predictor.format_prediction(preds)
    overlay_rgb = overlay_gradcam(img_rgb, heatmap, alpha=alpha)
    return prediction, heatmap, overlay_rgb
