"""Script auxiliar para filtrar las 6 clases objetivo desde el dataset completo WikiArt."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CLASSES


def crear_dataset_filtrado(
    origen: str | Path,
    destino: str | Path,
    estilos: Sequence[str] = CLASSES,
) -> None:
    """Copia las subcarpetas de estilos artísticos seleccionados desde origen a destino."""
    origen_path = Path(origen)
    destino_path = Path(destino)

    if not origen_path.is_dir():
        raise NotADirectoryError(
            f"La ruta de origen '{origen_path}' no es válida. "
            "Define WIKIART_DIR o pasa --source."
        )

    destino_path.mkdir(parents=True, exist_ok=True)
    print(f"Carpeta de destino: {destino_path.resolve()}")
    print(f"Iniciando extracción de {len(estilos)} estilos...")

    for estilo in estilos:
        ruta_origen = origen_path / estilo
        ruta_destino = destino_path / estilo

        if not ruta_origen.is_dir():
            print(f"[ERROR] No se encontró la carpeta '{estilo}' en {origen_path}")
            continue

        if ruta_destino.exists():
            n_existentes = sum(1 for p in ruta_destino.iterdir() if p.is_file())
            print(f"[SKIP] '{estilo}' ya existe con {n_existentes} imágenes.")
            continue

        shutil.copytree(ruta_origen, ruta_destino)
        n_imgs = sum(1 for p in ruta_destino.iterdir() if p.is_file())
        print(f"[OK] {estilo}: copiado con éxito ({n_imgs} imágenes).")

    print("Proceso completado.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filtra las 6 clases de interés desde WikiArt hacia un directorio limpio."
    )
    parser.add_argument(
        "--source",
        default=os.environ.get("WIKIART_DIR", str(Path("Dataset") / "WikiArt")),
        help="Ruta a la carpeta raíz de WikiArt (27 estilos).",
    )
    parser.add_argument(
        "--dest",
        default=os.environ.get(
            "DATASET_DIR", str(Path("Dataset") / "dataset_proyecto_final")
        ),
        help="Ruta de salida para el dataset filtrado.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(CLASSES),
        help="Lista de estilos a extraer.",
    )
    args = parser.parse_args()
    crear_dataset_filtrado(args.source, args.dest, args.classes)


if __name__ == "__main__":
    main()
