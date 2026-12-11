"""Evaluate a trained model on the independent test set.

    python training/evaluate.py --model cnn
    python training/evaluate.py --model efficientnet

Outputs (training/results/<model>/): metrics.json, confusion_matrix.png, roc_curve.png,
gradcam_examples.png, predictions.csv. Also reports video-level accuracy
(mean of frame scores per video).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
import argparse
import json

import config  # sets KERAS_BACKEND
import keras
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

from config import MODEL_CONFIGS, MODELS_DIR, RESULTS_DIR, CLASS_NAMES, DATASET_DIR
from preprocessing.data_pipeline import make_dataset, load_image
from training.gradcam import GradCAM, overlay


def compute_metrics(y, score, thr=0.5):
    pred = (score >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, score),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def plot_confusion(cm, out, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center",
                    va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASS_NAMES); ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_roc(y, score, auc, out, title):
    fpr, tpr, _ = roc_curve(y, score)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(title); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_gradcam(model, df, img_size, out, n=4):
    cam = GradCAM(model)
    rng = np.random.default_rng(0)
    picks = [df[df.label == l].sample(n, random_state=int(rng.integers(1e6))) for l in (0, 1)]
    fig, axes = plt.subplots(4, n, figsize=(3 * n, 12))
    for r, sub in enumerate(picks):
        for c, (_, row) in enumerate(sub.iterrows()):
            img = load_image(DATASET_DIR / row.path, img_size)
            heat, s = cam.heatmap(img)
            axes[2 * r, c].imshow(img.astype("uint8"))
            axes[2 * r, c].set_title(f"true={CLASS_NAMES[row.label]}  P(fake)={s:.2f}", fontsize=9)
            axes[2 * r + 1, c].imshow(overlay(img.astype("uint8"), heat))
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODEL_CONFIGS), default="cnn")
    p.add_argument("--split", default="test")
    args = p.parse_args()

    cfg = MODEL_CONFIGS[args.model]
    out_dir = RESULTS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(MODELS_DIR / f"{args.model}.keras")

    ds, df = make_dataset(args.split, cfg["img_size"], cfg["batch_size"])
    score = model.predict(ds, verbose=1).ravel()
    y = df["label"].to_numpy()
    df["score_fake"] = score
    df.to_csv(out_dir / f"predictions_{args.split}.csv", index=False)

    frame = compute_metrics(y, score)
    vid = df.groupby("video").agg(label=("label", "first"), score=("score_fake", "mean"))
    video = compute_metrics(vid["label"].to_numpy(), vid["score"].to_numpy())
    report = {"model": args.model, "split": args.split, "n_images": len(df),
              "n_videos": len(vid), "frame_level": frame, "video_level": video}
    json.dump(report, open(out_dir / f"metrics_{args.split}.json", "w"), indent=2)

    print(classification_report(y, (score >= .5).astype(int), target_names=CLASS_NAMES, digits=4))
    for lvl in ("frame_level", "video_level"):
        m = report[lvl]
        print(f"[{lvl}] acc={m['accuracy']:.4f} prec={m['precision']:.4f} rec={m['recall']:.4f} "
              f"f1={m['f1']:.4f} auc={m['roc_auc']:.4f}")

    name = model.name
    plot_confusion(frame["confusion_matrix"], out_dir / "confusion_matrix.png",
                   f"{name} - {args.split}")
    plot_roc(y, score, frame["roc_auc"], out_dir / "roc_curve.png", f"{name} - {args.split}")
    plot_gradcam(model, df, cfg["img_size"], out_dir / "gradcam_examples.png")
    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
