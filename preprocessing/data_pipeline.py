"""Data loading pipeline (Keras PyDataset + OpenCV)."""
import math

import cv2
import numpy as np
import pandas as pd
import keras

from config import DATASET_DIR, SPLITS_CSV, SEED


def load_image(path, img_size):
    """Read an image as RGB float32 in [0, 255], resized to img_size x img_size.
    Normalisation is done inside the models (Rescaling layer / EfficientNet)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return img.astype("float32")


def augment(img, rng):
    """Light training augmentation: flip, random resized crop, brightness / contrast,
    slight rescaling and JPEG re-compression (so compression level is not a shortcut)."""
    h, w = img.shape[:2]
    img = np.ascontiguousarray(img, dtype="float32")
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
    if rng.random() < 0.5:
        s = rng.uniform(0.85, 1.0); ch, cw = int(h * s), int(w * s)
        y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        img = cv2.resize(np.ascontiguousarray(img[y:y + ch, x:x + cw]), (w, h))
    if rng.random() < 0.5:
        img = np.clip(img * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255)
    if rng.random() < 0.15:                                   # slight down-then-up scaling
        s = rng.uniform(0.6, 0.9)
        small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:                                    # JPEG re-compression
        _, enc = cv2.imencode(".jpg", np.clip(img, 0, 255).astype("uint8"),
                              [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])
        img = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return np.ascontiguousarray(img, dtype="float32")


class FaceDataset(keras.utils.PyDataset):
    def __init__(self, df, img_size, batch_size, training=False, **kwargs):
        super().__init__(**kwargs)
        self.paths = [DATASET_DIR / p for p in df["path"]]
        self.labels = df["label"].to_numpy(dtype="float32")
        self.img_size = img_size
        self.batch_size = batch_size
        self.training = training
        self.rng = np.random.default_rng(SEED)
        self.order = np.arange(len(self.paths))
        if training:
            self.rng.shuffle(self.order)

    def __len__(self):
        return math.ceil(len(self.paths) / self.batch_size)

    def __getitem__(self, idx):
        ids = self.order[idx * self.batch_size:(idx + 1) * self.batch_size]
        rng = np.random.default_rng() if self.training else None
        x = np.empty((len(ids), self.img_size, self.img_size, 3), dtype="float32")
        for i, j in enumerate(ids):
            img = load_image(self.paths[j], self.img_size)
            x[i] = augment(img, rng) if self.training else img
        return x, self.labels[ids]

    def on_epoch_end(self):
        if self.training:
            self.rng.shuffle(self.order)


def load_split(split, max_per_class=None):
    df = pd.read_csv(SPLITS_CSV)
    df = df[df["split"] == split]
    if max_per_class:
        df = pd.concat([g.sample(min(len(g), max_per_class), random_state=SEED)
                        for _, g in df.groupby("label")])
    return df.reset_index(drop=True)


def make_dataset(split, img_size, batch_size, max_per_class=None, workers=6):
    df = load_split(split, max_per_class)
    return FaceDataset(df, img_size, batch_size, training=(split == "train"),
                       workers=workers, use_multiprocessing=False, max_queue_size=16), df
