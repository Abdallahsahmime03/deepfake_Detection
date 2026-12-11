"""Train a model.

    python training/train.py --model cnn
    python training/train.py --model efficientnet

Loss: binary cross-entropy. Regularisation: data augmentation, dropout,
early stopping, ReduceLROnPlateau. The best model (val AUC) is saved to models/trained_model/.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
import argparse
import json
import time

import config  # sets KERAS_BACKEND before keras is imported
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MODEL_CONFIGS, MODELS_DIR, RESULTS_DIR, SEED
from preprocessing.data_pipeline import make_dataset
from training.models import build_model, set_backbone_trainable


def metrics():
    return [keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall")]


def callbacks(name, patience):
    MODELS_DIR.mkdir(exist_ok=True)
    return [
        keras.callbacks.ModelCheckpoint(MODELS_DIR / f"{name}.keras", monitor="val_auc",
                                        mode="max", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1,
                                          min_lr=1e-6, verbose=1),
        keras.callbacks.CSVLogger(RESULTS_DIR / name / "history.csv", append=True),
    ]


def plot_history(history, out):
    keys = [("loss", "Loss"), ("accuracy", "Accuracy"), ("auc", "ROC-AUC")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (k, title) in zip(axes, keys):
        ax.plot(history[k], label="train")
        ax.plot(history["val_" + k], label="validation")
        ax.set_title(title); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODEL_CONFIGS), default="cnn")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--warmup-epochs", type=int, default=2,
                   help="EfficientNet only: epochs with frozen backbone before fine-tuning")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-per-class", type=int, default=None,
                   help="subsample the training set (per class) for faster experiments")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    keras.utils.set_random_seed(SEED)
    cfg = MODEL_CONFIGS[args.model]
    out_dir = RESULTS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "history.csv").unlink(missing_ok=True)

    train_ds, train_df = make_dataset("train", cfg["img_size"], cfg["batch_size"],
                                      args.max_per_class, args.workers)
    val_ds, val_df = make_dataset("val", cfg["img_size"], cfg["batch_size"], None, args.workers)
    print(f"backend={keras.backend.backend()}  train={len(train_df)}  val={len(val_df)}")

    model = build_model(args.model, cfg["img_size"])
    history = {}
    t0 = time.time()

    def fit(lr, epochs, initial_epoch=0):
        model.compile(optimizer=keras.optimizers.Adam(lr, clipnorm=1.0), loss="binary_crossentropy",
                      metrics=metrics())
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                      initial_epoch=initial_epoch,
                      callbacks=callbacks(args.model, args.patience))
        for k, v in h.history.items():
            history.setdefault(k, []).extend(v)
        return len(history["loss"])

    if args.model == "efficientnet":
        # Phase 1: train only the new classification head
        set_backbone_trainable(model, False, model.base_layer_names)
        done = fit(1e-3, args.warmup_epochs)
        # Phase 2: fine-tune the whole network with a small learning rate
        set_backbone_trainable(model, True, model.base_layer_names)
        fit(args.lr or 1e-4, args.epochs, initial_epoch=done)
    else:
        model.summary()
        fit(args.lr or 1e-4, args.epochs)  # 1e-3 diverges with the Flatten+Dense head

    history = {k: [float(x) for x in v] for k, v in history.items() if k != "learning_rate"}
    json.dump(history, open(out_dir / "history.json", "w"), indent=2)
    plot_history(history, out_dir / "learning_curves.png")
    print(f"Training finished in {(time.time() - t0) / 60:.1f} min. "
          f"Best model: {MODELS_DIR / (args.model + '.keras')}")


if __name__ == "__main__":
    main()
