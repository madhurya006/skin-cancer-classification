"""Model loading and inference for the ResNet-50 skin-lesion classifier."""
import json
import pickle
from pathlib import Path

import numpy as np

IMG_SIZE = (150, 150)  # must match train.py


def load_legacy_h5(path: Path, n_classes: int):
    """Rebuild the original v1 architecture (ResNet50 -> Flatten -> Dense512 -> Dense)
    and load weights from a Keras 2 .h5 file layer by layer."""
    import h5py
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import ResNet50

    base = ResNet50(weights=None, include_top=False, input_shape=(*IMG_SIZE, 3))
    model = models.Sequential([
        layers.Input((*IMG_SIZE, 3)), base, layers.Flatten(),
        layers.Dense(512, activation="relu", name="dense"),
        layers.Dense(n_classes, activation="softmax", name="dense_1"),
    ])
    with h5py.File(path, "r") as f:
        root = f["model_weights"]

        def assign(layer, group):
            values = []
            for w in layer.weights:
                key = w.path.split("/")[-1] if hasattr(w, "path") else w.name.split("/")[-1].split(":")[0]
                values.append(group[f"{key}:0"][()])
            layer.set_weights(values)

        for layer in base.layers:
            if layer.weights:
                assign(layer, root["resnet50"][layer.name])
        for name in ("dense", "dense_1"):
            assign(model.get_layer(name), root[name][name])
    return model


class SkinLesionClassifier:
    def __init__(self, model_path: Path, class_names_path: Path):
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self._model = None
        self.class_names = self._load_class_names()

    def _load_class_names(self):
        if self.class_names_path.exists():
            return json.loads(self.class_names_path.read_text())
        legacy = self.class_names_path.with_name("class_names.pkl")
        if legacy.exists():
            with open(legacy, "rb") as f:
                return list(pickle.load(f))
        return ["benign", "malignant"]

    @property
    def ready(self) -> bool:
        return self.model_path.exists()

    def _load(self):
        if self._model is None:
            if not self.ready:
                raise RuntimeError(
                    f"Model file not found at {self.model_path}. "
                    "Download ResNet50_model.h5 from the GitHub release (see README)."
                )
            from tensorflow.keras.models import load_model  # lazy: slow import
            try:
                self._model = load_model(self.model_path, compile=False)
            except Exception:
                # Models saved by Keras 2 (TF <= 2.15) with a nested ResNet50 don't
                # deserialize on Keras 3. Rebuild the architecture and copy weights by name.
                self._model = load_legacy_h5(self.model_path, len(self.class_names))
        return self._model

    def predict(self, image_path: Path) -> dict:
        from tensorflow.keras.utils import img_to_array, load_img

        model = self._load()
        img = load_img(image_path, target_size=IMG_SIZE)
        batch = np.expand_dims(img_to_array(img) / 255.0, axis=0)
        probs = model.predict(batch, verbose=0)[0]
        idx = int(np.argmax(probs))
        return {
            "label": self.class_names[idx],
            "confidence": float(probs[idx]) * 100,
            "probabilities": {
                name: float(p) * 100 for name, p in zip(self.class_names, probs)
            },
        }

    def training_stats(self) -> dict:
        """Metrics written by train.py (models/metrics.json), if present."""
        path = self.model_path.with_name("metrics.json")
        if path.exists():
            return json.loads(path.read_text())
        return {}
