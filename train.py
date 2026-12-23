"""Train the ResNet-50 benign/malignant classifier.

Two phases:
  1. Frozen ImageNet backbone, train the new head.
  2. Unfreeze the last ResNet stage (conv5_*) and fine-tune at a low learning rate.

Usage:
  python train.py --train-dir data/train --val-dir data/val --epochs 10 --fine-tune-epochs 5

Each directory needs one sub-folder per class (benign/, malignant/).
Outputs go to models/: ResNet50_model.h5, class_names.json, metrics.json,
and plots to static/metrics/.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models, optimizers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (150, 150)
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
PLOT_DIR = ROOT / "static" / "metrics"


def make_generators(train_dir, val_dir, batch_size):
    # Data augmentation on the training set only
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        shear_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,  # lesions have no canonical orientation
        brightness_range=(0.85, 1.15),
        fill_mode="reflect",
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)
    train = train_gen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=batch_size, class_mode="categorical")
    val = val_gen.flow_from_directory(
        val_dir, target_size=IMG_SIZE, batch_size=batch_size, class_mode="categorical",
        classes=list(train.class_indices), shuffle=False)
    return train, val


def build_model(n_classes):
    base = ResNet50(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    base.trainable = False
    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    return model, base


def plot_history(histories):
    hist = {k: sum((h.history[k] for h in histories), []) for k in histories[0].history}
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for metric, fname in [("accuracy", "accuracy_plot.png"), ("loss", "loss_plot.png")]:
        plt.figure(figsize=(6.4, 4.8))
        plt.plot(hist[metric], label=f"Training {metric}")
        plt.plot(hist[f"val_{metric}"], label=f"Validation {metric}")
        if len(histories) > 1:
            plt.axvline(len(histories[0].history[metric]) - 0.5, ls="--", c="grey",
                        label="Start fine-tuning")
        plt.xlabel("Epoch"); plt.ylabel(metric.title()); plt.legend(); plt.tight_layout()
        plt.savefig(PLOT_DIR / fname, dpi=100); plt.close()


def plot_confusion(cm, names):
    plt.figure(figsize=(4.8, 4.2))
    plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center",
                 color="white" if v > cm.max() / 2 else "black")
    plt.xticks(range(len(names)), names); plt.yticks(range(len(names)), names)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix")
    plt.tight_layout(); plt.savefig(PLOT_DIR / "confusion_matrix.png", dpi=100); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="data/train")
    ap.add_argument("--val-dir", default="data/val")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--fine-tune-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    train, val = make_generators(args.train_dir, args.val_dir, args.batch_size)
    names = list(train.class_indices.keys())
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "class_names.json").write_text(json.dumps(names))

    weights = compute_class_weight("balanced", classes=np.unique(train.classes), y=train.classes)
    class_weight = dict(enumerate(weights))

    model, base = build_model(len(names))
    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    model.compile(optimizer=optimizers.Adam(1e-3), loss="categorical_crossentropy",
                  metrics=["accuracy"])
    h1 = model.fit(train, validation_data=val, epochs=args.epochs,
                   class_weight=class_weight, callbacks=cbs)
    histories = [h1]

    if args.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers:
            layer.trainable = layer.name.startswith("conv5_")
        model.compile(optimizer=optimizers.Adam(1e-5), loss="categorical_crossentropy",
                      metrics=["accuracy"])
        histories.append(model.fit(train, validation_data=val, epochs=args.fine_tune_epochs,
                                   class_weight=class_weight, callbacks=cbs))

    model.save(MODEL_DIR / "ResNet50_model.h5")
    plot_history(histories)

    probs = model.predict(val, verbose=0)
    y_pred = probs.argmax(axis=1)
    y_true = val.classes
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, names)
    report = classification_report(y_true, y_pred, target_names=names, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=names))

    metrics = {
        "val_accuracy": round(report["accuracy"] * 100, 2),
        "per_class": {n: {k: round(report[n][k] * 100, 2) for k in ("precision", "recall", "f1-score")}
                      for n in names},
        "confusion_matrix": cm.tolist(),
        "train_images": int(train.samples),
        "val_images": int(val.samples),
        "class_names": names,
    }
    if len(names) == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, probs[:, 1])), 4)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
