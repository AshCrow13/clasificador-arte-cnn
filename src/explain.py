"""Explicabilidad visual mediante Grad-CAM sobre el backbone convolucional."""

from typing import Optional, Tuple

import numpy as np


def _find_last_conv_layer_name(functional_model) -> str:
    """Encuentra el nombre de la última capa con activaciones 4D dentro de un modelo."""
    for layer in reversed(functional_model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if isinstance(output_shape, tuple) and len(output_shape) == 4:
            return layer.name
    raise ValueError("No se encontró ninguna capa convolucional 4D para Grad-CAM.")


def compute_gradcam_heatmap(
    model,
    img_batch: np.ndarray,
    class_index: Optional[int] = None,
) -> np.ndarray:
    """Calcula el mapa de calor Grad-CAM normalizado en [0, 1] para un batch (1, H, W, 3)."""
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

            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            target_score = preds[:, class_index]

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
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            target_score = preds[:, class_index]

        grads = tape.gradient(target_score, conv_outputs)

    if grads is None:
        raise RuntimeError("No se pudieron calcular gradientes para Grad-CAM.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Superpone un mapa de calor Grad-CAM sobre la imagen RGB original."""
    import cv2

    height, width = img_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap.astype(np.float32), (width, height))
    heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    base_uint8 = np.uint8(np.clip(img_rgb, 0, 255))
    overlay = cv2.addWeighted(base_uint8, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return overlay


def explain_image(
    predictor,
    img_rgb: np.ndarray,
    alpha: float = 0.45,
    class_index: Optional[int] = None,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """Ejecuta predicción + Grad-CAM y retorna (predicción, heatmap_2d, overlay_rgb)."""
    resized_rgb, img_batch = predictor.preprocess_rgb(img_rgb)
    prediction = predictor.predict_array(resized_rgb)
    target_idx = class_index if class_index is not None else prediction["class_index"]
    heatmap = compute_gradcam_heatmap(predictor.model, img_batch, class_index=target_idx)
    overlay_rgb = overlay_gradcam(img_rgb, heatmap, alpha=alpha)
    return prediction, heatmap, overlay_rgb
