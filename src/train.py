"""Pipeline de entrenamiento y fine-tuning Nivel 3 preparado para ejecución en GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.config import BATCH_SIZE, CLASSES, IMG_SIZE, MODELS_DIR, SEED, SUPPORTED_BACKBONES
from src.data import (
    build_dataset_dataframe,
    clean_corrupt_images,
    compute_balanced_class_weights,
    create_data_generators,
    split_dataset_by_artist,
)
from src.models import build_model, load_trained_model, save_model_metadata, unfreeze_for_finetuning


def train_pipeline(
    dataset_dir: str | Path,
    backbone: str = "resnet50v2",
    epochs_base: int = 15,
    epochs_ft: int = 20,
    batch_size: int = BATCH_SIZE,
    img_size: int = IMG_SIZE,
    output_dir: str | Path = MODELS_DIR,
    clean_corrupt: bool = False,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Ejecuta entrenamiento en 2 etapas con split por artista, preprocess_input y test aislado."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    if clean_corrupt:
        checked, deleted = clean_corrupt_images(dataset_dir, dry_run=False)
        print(f"Limpieza completada: {checked} revisadas, {deleted} corruptas eliminadas.")

    df = build_dataset_dataframe(dataset_dir, classes=CLASSES)
    if df.empty:
        raise RuntimeError(f"No se encontraron imágenes válidas en '{dataset_dir}'.")

    train_df, val_df, test_df = split_dataset_by_artist(
        df, val_size=0.15, test_size=0.15, seed=seed
    )
    print(
        f"Partición por artista -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}"
    )

    preprocess_mode = backbone.lower().strip()
    train_gen, val_gen, test_gen = create_data_generators(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        preprocess_mode=preprocess_mode,
        img_size=img_size,
        batch_size=batch_size,
        classes=CLASSES,
        seed=seed,
    )
    class_weights = compute_balanced_class_weights(train_gen.classes)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / f"{backbone}_nivel3_best.keras"

    model, base_model = build_model(
        backbone_name=backbone,
        num_classes=len(CLASSES),
        img_size=img_size,
    )

    callbacks_base = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]
    print(f"\n[Etapa 1/2] Entrenando cabeza clasificadora ({backbone} congelado)...")
    hist_base = model.fit(
        train_gen,
        epochs=epochs_base,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks_base,
        verbose=1,
    )
    best_base_val_acc = float(max(hist_base.history.get("val_accuracy") or [0.0]))

    callbacks_ft = [
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
    ]
    print(f"\n[Etapa 2/2] Fine-Tuning ({backbone}, BatchNorm congelado)...")
    unfreeze_for_finetuning(
        model,
        base_model,
        unfreeze_ratio=0.2,
        learning_rate=1e-5,
        freeze_batchnorm=True,
    )
    hist_ft = model.fit(
        train_gen,
        epochs=epochs_ft,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks_ft,
        verbose=1,
    )
    best_ft_val_acc = float(max(hist_ft.history.get("val_accuracy") or [0.0]))

    # Guardar modelo final con pesos restaurados de EarlyStopping
    final_model_path = output_path / f"{backbone}_nivel3_final.keras"
    model.save(str(final_model_path))

    def evaluate_and_build_metadata(eval_model) -> Dict[str, Any]:
        test_gen.reset()
        y_prob = eval_model.predict(test_gen, verbose=1)
        y_pred = np.argmax(y_prob, axis=1)
        y_true = np.asarray(test_gen.classes)

        test_acc_val = float(accuracy_score(y_true, y_pred))
        report_dict = classification_report(
            y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred).tolist()
        return {
            "classes": list(CLASSES),
            "img_size": img_size,
            "preprocess_mode": preprocess_mode,
            "backbone": backbone,
            "split_strategy": "artist_grouped_train_val_test",
            "metrics": {
                "best_base_val_accuracy": best_base_val_acc,
                "best_finetuned_val_accuracy": best_ft_val_acc,
                "test_accuracy": test_acc_val,
                "classification_report": report_dict,
                "confusion_matrix": cm,
            },
        }

    # Evaluación y metadatos del modelo final guardado
    metadata = evaluate_and_build_metadata(model)
    save_model_metadata(final_model_path, metadata)

    # Si existe checkpoint por val_accuracy, evaluarlo de forma independiente para su .meta.json
    if checkpoint_path.exists():
        best_model = load_trained_model(checkpoint_path)
        best_metadata = evaluate_and_build_metadata(best_model)
        save_model_metadata(checkpoint_path, best_metadata)

    test_acc = metadata["metrics"]["test_accuracy"]
    print(f"\nTest Accuracy (conjunto aislado): {test_acc:.2%}")
    print(f"Modelo y metadatos guardados en: {final_model_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrenamiento Nivel 3 (split por artista, preprocess_input y Test aislado)."
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Ruta al dataset completo filtrado (subcarpetas por estilo artístico).",
    )
    parser.add_argument(
        "--backbone",
        default="resnet50v2",
        choices=SUPPORTED_BACKBONES,
        help="Arquitectura base de Transfer Learning.",
    )
    parser.add_argument("--epochs-base", type=int, default=15)
    parser.add_argument("--epochs-ft", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--output-dir", default=str(MODELS_DIR))
    parser.add_argument("--clean-corrupt", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    summary = train_pipeline(
        dataset_dir=args.dataset_dir,
        backbone=args.backbone,
        epochs_base=args.epochs_base,
        epochs_ft=args.epochs_ft,
        batch_size=args.batch_size,
        img_size=args.img_size,
        output_dir=args.output_dir,
        clean_corrupt=args.clean_corrupt,
        seed=args.seed,
    )
    print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
