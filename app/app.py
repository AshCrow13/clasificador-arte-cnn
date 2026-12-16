"""Interfaz web Gradio para clasificar estilos artísticos y visualizar Grad-CAM."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import gradio as gr

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import SAMPLES_DIR, resolve_model_path
from src.explain import explain_image
from src.models import load_model_metadata
from src.predict import ArtStylePredictor

_PREDICTOR: Optional[ArtStylePredictor] = None


def _get_predictor() -> ArtStylePredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = ArtStylePredictor(model_path=resolve_model_path())
        _ = _PREDICTOR.model
    return _PREDICTOR


def _build_examples() -> list[list[str]]:
    candidates = [
        SAMPLES_DIR / "Abstract_Expressionism" / "hans-hofmann_cathedral-1959.jpg",
        SAMPLES_DIR / "Cubism" / "fernand-leger_chimneys-on-rooftops-1911.jpg",
        SAMPLES_DIR / "Impressionism" / "childe-hassam_saint-mark-s-in-the-bowery.jpg",
        SAMPLES_DIR / "Pop_Art" / "andy-warhol_self-portrait-1.jpg",
        SAMPLES_DIR / "Realism" / "gustave-courbet_the-black-creek-1865.jpg",
        SAMPLES_DIR / "Ukiyo_e" / "hiroshige_ashida.jpg",
    ]
    return [[str(p)] for p in candidates if p.is_file()]


def predict_and_explain(image_rgb, use_gradcam: bool, alpha: float):
    """Clasifica una obra de arte y opcionalmente genera su mapa de calor Grad-CAM."""
    if image_rgb is None:
        return {}, None, "Sube una pintura o selecciona uno de los ejemplos inferiores."

    try:
        predictor = _get_predictor()
    except FileNotFoundError as exc:
        msg = (
            f"**Modelo no encontrado:** `{exc}`\n\n"
            "Coloca un archivo de pesos `.keras` compatible dentro de `models/` "
            "o define `MODEL_PATH` / `MODEL_URL`."
        )
        return {}, None, msg
    except Exception as exc:
        return {}, None, f"**Error al cargar el modelo:** `{exc}`"

    try:
        if use_gradcam:
            result, _, overlay_rgb = explain_image(predictor, image_rgb, alpha=float(alpha))
        else:
            result = predictor.predict_array(image_rgb)
            overlay_rgb = None
    except Exception as exc:
        return {}, None, f"**Error al procesar la imagen:** `{exc}`"

    label_scores = {
        label: prob / 100.0 for label, prob in result["probabilities_es"].items()
    }
    summary = (
        f"### Predicción: **{result['style_es']}** (`{result['style']}`)\n"
        f"- **Confianza:** {result['confidence']:.2f}%\n"
        f"- **Preprocesamiento activo:** `{predictor.preprocess_mode}`\n"
        f"- **Modelo:** `{predictor.model_path.name}`"
    )
    return label_scores, overlay_rgb, summary


def _build_header_description() -> str:
    """Construye la descripción del encabezado de forma dinámica según los metadatos locales."""
    model_path = resolve_model_path()
    if model_path.is_file():
        meta = load_model_metadata(model_path)
        backbone = str(meta.get("backbone", "CNN")).upper()
        metrics = meta.get("metrics") if isinstance(meta.get("metrics"), dict) else {}
        test_acc = metrics.get("test_accuracy")
        val_acc = metrics.get("best_finetuned_val_accuracy")
        if isinstance(test_acc, (int, float)):
            model_info = f"**{backbone}** (`{model_path.name}` · {test_acc:.2%} test accuracy)"
        elif isinstance(val_acc, (int, float)):
            model_info = f"**{backbone}** (`{model_path.name}` · {val_acc:.2%} val accuracy)"
        else:
            model_info = f"**{backbone}** (`{model_path.name}`)"
    else:
        model_info = "**CNN** (sin pesos locales cargados; configura `models/`, `MODEL_PATH` o `MODEL_URL`)"

    return (
        "# Clasificador de Estilos Artísticos con Deep Learning\n"
        f"Clasifica pinturas en **6 movimientos artísticos** usando {model_info} "
        "y visualiza con **Grad-CAM** qué trazos y regiones influyen en la decisión del modelo."
    )


def build_demo() -> gr.Blocks:
    """Construye la aplicación Gradio."""
    with gr.Blocks(title="Clasificador de Estilos Artísticos (CNN + Grad-CAM)") as demo:
        gr.Markdown(_build_header_description())

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="numpy", label="Obra de arte")
                use_gradcam = gr.Checkbox(
                    value=True,
                    label="Generar mapa de calor Grad-CAM",
                )
                alpha_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.8,
                    value=0.45,
                    step=0.05,
                    label="Opacidad del mapa Grad-CAM",
                )
                run_btn = gr.Button("Clasificar obra", variant="primary")

            with gr.Column(scale=1):
                output_label = gr.Label(
                    num_top_classes=6,
                    label="Probabilidades por estilo artístico",
                )
                output_gradcam = gr.Image(
                    type="numpy",
                    label="Explicabilidad visual (Grad-CAM)",
                )
                output_summary = gr.Markdown()

        examples = _build_examples()
        if examples:
            gr.Examples(
                examples=examples,
                inputs=[input_image],
                label="Ejemplos incluidos en el repositorio (uno por estilo)",
            )

        run_btn.click(
            fn=predict_and_explain,
            inputs=[input_image, use_gradcam, alpha_slider],
            outputs=[output_label, output_gradcam, output_summary],
        )

    return demo


def main() -> None:
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo = build_demo()
    demo.launch(server_name=server_name, server_port=port)


if __name__ == "__main__":
    main()
