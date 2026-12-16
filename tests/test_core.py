"""Tests unitarios para configuración, preprocesamiento, partición por artista y carga de modelos."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.config as config_mod
from src.config import CLASSES, MODELS_DIR, SAMPLES_DIR, resolve_model_path
from src.data import extract_artist_from_filename
from src.models import is_hdf5_file, load_model_metadata, save_model_metadata

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class TestConfigAndMetadata(unittest.TestCase):
    def test_classes_count_and_names(self):
        self.assertEqual(len(CLASSES), 6)
        self.assertIn("Abstract_Expressionism", CLASSES)
        self.assertIn("Ukiyo_e", CLASSES)

    def test_samples_directory_exists(self):
        self.assertTrue(SAMPLES_DIR.is_dir())

    def test_resolve_model_path_explicit_and_env(self):
        explicit = resolve_model_path("custom/model.keras")
        self.assertEqual(explicit, Path("custom/model.keras"))

        with patch.dict(os.environ, {"MODEL_PATH": "env/custom_model.keras"}, clear=False):
            self.assertEqual(resolve_model_path(), Path("env/custom_model.keras"))

    def test_resolve_model_path_prefers_nivel3_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_models = Path(tmpdir) / "models"
            tmp_root = Path(tmpdir) / "root"
            tmp_models.mkdir()
            tmp_root.mkdir()

            legacy = tmp_models / "temp_resnet50_finetuned.keras"
            best = tmp_models / "resnet50v2_nivel3_best.keras"
            final = tmp_models / "resnet50v2_nivel3_final.keras"
            legacy.write_bytes(b"legacy")

            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(config_mod, "MODELS_DIR", tmp_models), \
                 patch.object(config_mod, "ROOT_DIR", tmp_root):
                self.assertEqual(resolve_model_path(), legacy)

                best.write_bytes(b"best")
                self.assertEqual(resolve_model_path(), best)

                final.write_bytes(b"final")
                self.assertEqual(resolve_model_path(), final)

    def test_extract_artist_from_filename(self):
        self.assertEqual(
            extract_artist_from_filename("andy-warhol_self-portrait-1.jpg"),
            "andy-warhol",
        )
        self.assertEqual(
            extract_artist_from_filename("fernand-leger_chimneys-on-rooftops-1911.jpg"),
            "fernand-leger",
        )
        self.assertEqual(extract_artist_from_filename("sin_guion_bajo"), "sin")
        self.assertEqual(extract_artist_from_filename("obra-sin-artista.png"), "obra-sin-artista")

    def test_is_hdf5_file_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            h5_path = tmp / "fake_h5.keras"
            h5_path.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 16)
            zip_path = tmp / "fake_zip.keras"
            zip_path.write_bytes(b"PK\x03\x04" + b"\x00" * 16)

            self.assertTrue(is_hdf5_file(h5_path))
            self.assertFalse(is_hdf5_file(zip_path))
            self.assertFalse(is_hdf5_file(tmp / "missing.keras"))

        real_model = MODELS_DIR / "temp_resnet50_finetuned.keras"
        if real_model.is_file():
            self.assertTrue(is_hdf5_file(real_model))

    def test_metadata_roundtrip_and_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "modelo.keras"
            with self.assertWarns(UserWarning):
                defaults = load_model_metadata(model_path)
            self.assertEqual(defaults["preprocess_mode"], "legacy_rescale")
            self.assertEqual(defaults["classes"], CLASSES)

            custom = {
                "classes": CLASSES,
                "img_size": 224,
                "preprocess_mode": "resnet50v2",
                "backbone": "resnet50v2",
            }
            save_model_metadata(model_path, custom)
            loaded = load_model_metadata(model_path)
            self.assertEqual(loaded["preprocess_mode"], "resnet50v2")


@unittest.skipUnless(HAS_NUMPY, "Requiere numpy")
class TestPreprocessingAndPredictor(unittest.TestCase):
    def test_preprocess_modes(self):
        import numpy as np
        from src.data import preprocess_image_array

        img = np.array([[[0, 128, 255]]], dtype=np.uint8)

        legacy = preprocess_image_array(img, "legacy_rescale")
        self.assertAlmostEqual(float(legacy[0, 0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(legacy[0, 0, 2]), 1.0, places=5)

        resnet = preprocess_image_array(img, "resnet50v2")
        self.assertAlmostEqual(float(resnet[0, 0, 0]), -1.0, places=5)
        self.assertAlmostEqual(float(resnet[0, 0, 2]), 1.0, places=5)

        vgg = preprocess_image_array(img, "vgg16")
        # RGB [0, 128, 255] -> BGR [255, 128, 0] minus [103.939, 116.779, 123.68]
        self.assertAlmostEqual(float(vgg[0, 0, 0]), 255.0 - 103.939, places=3)
        self.assertAlmostEqual(float(vgg[0, 0, 2]), 0.0 - 123.68, places=3)

        eff = preprocess_image_array(img, "efficientnetv2b0")
        self.assertAlmostEqual(float(eff[0, 0, 2]), 255.0, places=5)

        with self.assertRaises(ValueError):
            preprocess_image_array(img, "desconocido")

    def test_predictor_with_mock_model(self):
        import numpy as np
        from src.predict import ArtStylePredictor

        class DummyModel:
            def predict(self, batch, verbose=0):
                self.last_shape = batch.shape
                return np.array([[0.05, 0.70, 0.10, 0.05, 0.05, 0.05]], dtype=np.float32)

        dummy = DummyModel()
        predictor = ArtStylePredictor(
            model=dummy,
            metadata={"classes": CLASSES, "img_size": 224, "preprocess_mode": "legacy_rescale"},
        )
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        result = predictor.predict_array(img)

        self.assertEqual(dummy.last_shape, (1, 224, 224, 3))
        self.assertEqual(result["style"], "Cubism")
        self.assertAlmostEqual(result["confidence"], 70.0, places=4)

        if HAS_CV2:
            gray_3d = np.zeros((128, 128, 1), dtype=np.uint8)
            resized_rgb, batch = predictor.preprocess_rgb(gray_3d)
            self.assertEqual(resized_rgb.shape, (224, 224, 3))
            self.assertEqual(batch.shape, (1, 224, 224, 3))

    @unittest.skipUnless(HAS_CV2, "Requiere opencv-python")
    def test_overlay_gradcam_handles_rgb_rgba_gray(self):
        import numpy as np
        from src.explain import overlay_gradcam

        heatmap = np.linspace(0.0, 1.0, 49, dtype=np.float32).reshape(7, 7)
        for img in (
            np.zeros((32, 40, 3), dtype=np.uint8),
            np.zeros((32, 40, 4), dtype=np.uint8),
            np.zeros((32, 40), dtype=np.uint8),
        ):
            out = overlay_gradcam(img, heatmap, alpha=0.45)
            self.assertEqual(out.shape, (32, 40, 3))
            self.assertEqual(out.dtype, np.uint8)


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "Requiere pandas y scikit-learn")
class TestArtistSplit(unittest.TestCase):
    def test_split_by_artist_no_leakage(self):
        import pandas as pd
        from src.data import split_dataset_by_artist

        rows = []
        for cls_idx, label in enumerate(CLASSES):
            for artist_i in range(6):
                artist = f"artist_{cls_idx}_{artist_i}"
                for img_i in range(2):
                    rows.append(
                        {
                            "filepath": f"samples/{label}/{artist}_{img_i}.jpg",
                            "label": label,
                            "class_idx": cls_idx,
                            "artist": artist,
                        }
                    )
        df = pd.DataFrame(rows)
        train_df, val_df, test_df = split_dataset_by_artist(
            df, val_size=0.15, test_size=0.15, seed=42
        )

        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(df))
        tr_artists = set(train_df["artist"])
        va_artists = set(val_df["artist"])
        te_artists = set(test_df["artist"])

        self.assertTrue(tr_artists.isdisjoint(va_artists))
        self.assertTrue(tr_artists.isdisjoint(te_artists))
        self.assertTrue(va_artists.isdisjoint(te_artists))


if __name__ == "__main__":
    unittest.main()
