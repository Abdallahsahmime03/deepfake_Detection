"""Generates train_cnn_colab.ipynb from the cells below (keeps the notebook diff-friendly).

    python notebooks/build_notebook.py
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(r"""
# Détection d'images faciales Deepfake : entraînement du CNN (Google Colab)

**ENISO – Génie Informatique Appliquée**

Ce notebook entraîne le CNN personnalisé (Real / Fake) sur Celeb-DF v2 et enregistre un
**journal d'entraînement** (`training_log.json`) que l'interface graphique du projet
(`/network` dans l'application web) utilise pour montrer le réseau et la façon dont il apprend.

### Avant de commencer
1. **Exécution → Modifier le type d'exécution → GPU (T4)**.
2. Dans Google Drive, créez le dossier **`MyDrive/Deepfake-Detection/`** et déposez-y le dataset
   compressé : `dataset.zip` (le dossier `dataset/` du projet, avec `real/` et `fake/`) **ou**
   `archive.zip` (l'archive Celeb-DF d'origine). Les images sont rangées automatiquement dans
   `dataset/real` et `dataset/fake`, comme dans le projet local.
3. **Exécution → Tout exécuter**.

Les résultats sont écrits dans `MyDrive/Deepfake-Detection/` avec **la même arborescence que le projet** :

| Fichier (Drive) | Rôle |
|---|---|
| `models/trained_model/cnn.keras` | modèle entraîné (utilisé par l'application web) |
| `webapp/static/training_log.json` | journal pour l'interface `/network` |
| `training/results/cnn_colab/` | courbes, métriques, matrice de confusion, ROC, Grad-CAM |
""")

code(r"""
# 1. Environnement et chemins
import os, sys
IN_COLAB = "google.colab" in sys.modules
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_DIR = "/content/drive/MyDrive/Deepfake-Detection"   # sorties (même arborescence que le projet)
    DATASET_DIR = "/content/Deepfake-Detection/dataset"         # disque local Colab (rapide)
else:  # exécution locale (tests) : le notebook est dans Deepfake-Detection/notebooks/
    PROJECT_DIR = os.environ.get("DEEPFAKE_PROJECT", os.path.abspath(".."))
    DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")

MODEL_DIR = os.path.join(PROJECT_DIR, "models", "trained_model")
RESULTS_DIR = os.path.join(PROJECT_DIR, "training", "results", os.environ.get("RUN_NAME", "cnn_colab"))
STATIC_DIR = os.path.join(PROJECT_DIR, "webapp", "static")
OUT_DIR = RESULTS_DIR
for d in (MODEL_DIR, RESULTS_DIR, STATIC_DIR):
    os.makedirs(d, exist_ok=True)
print("Projet :", PROJECT_DIR, "\nDataset :", DATASET_DIR)
""")

code(r"""
# 2. Dataset -> dataset/real et dataset/fake (copie sur le disque local de Colab, bien plus rapide que Drive)
import zipfile, shutil, time
def n_images(cls):
    d = os.path.join(DATASET_DIR, cls)
    return len(os.listdir(d)) if os.path.isdir(d) else 0

if n_images("real") == 0 or n_images("fake") == 0:
    zips = [os.path.join(PROJECT_DIR, z) for z in ("dataset.zip", "archive.zip")]
    zip_path = next((z for z in zips if os.path.exists(z)), None)
    assert zip_path, f"Déposez dataset.zip ou archive.zip dans {PROJECT_DIR}"
    t = time.time()
    print("Copie depuis Drive :", zip_path); shutil.copy(zip_path, "/content/data.zip")
    print("Décompression vers dataset/real et dataset/fake...")
    for cls in ("real", "fake"):
        os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)
    with zipfile.ZipFile("/content/data.zip") as z:
        for m in z.infolist():
            parts = m.filename.replace("\\", "/").split("/")
            if m.is_dir() or not parts[-1].lower().endswith(".jpg"):
                continue
            cls = next((p for p in reversed(parts[:-1]) if p.lower() in ("real", "fake")), None)
            if cls:
                with z.open(m) as src, open(os.path.join(DATASET_DIR, cls.lower(), parts[-1]), "wb") as dst:
                    shutil.copyfileobj(src, dst)
    os.remove("/content/data.zip")
    print(f"Terminé en {time.time() - t:.0f} s")
print(f"dataset/real : {n_images('real')} images   dataset/fake : {n_images('fake')} images")
""")

code(r"""
# 3. Hyperparamètres
IMG_SIZE = int(os.environ.get("IMG_SIZE", 192))   # assez grand pour garder les artefacts fins
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))   # 32 sur un GPU de 4 Go en 192 px
EPOCHS = int(os.environ.get("EPOCHS", 20))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", 1e-4))   # 1e-3 fait diverger le classifieur Flatten+Dense
PATIENCE = 4                # early stopping (sur la val AUC)
SEED = 42
# Sous-échantillonnage pour un essai rapide (ex. 5000). None = tout le dataset.
MAX_PER_CLASS = int(os.environ["MAX_PER_CLASS"]) if "MAX_PER_CLASS" in os.environ else None
LOG_EVERY = 20              # enregistre la loss tous les N batchs (pour l'interface)
LIVE_SAVE_S = 20            # sauvegarde du journal toutes les N secondes (suivi en direct dans /network)
""")

code(r"""
# 4. Imports
import re, json, math, io, base64, random
from collections import defaultdict
import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt
import keras
from keras import layers
from PIL import Image
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

keras.utils.set_random_seed(SEED)
print("Keras", keras.__version__, "| backend :", keras.backend.backend())
if keras.backend.backend() == "tensorflow":
    import tensorflow as tf
    print("GPU :", tf.config.list_physical_devices("GPU") or "AUCUN (activez le GPU !)")
""")

md(r"""
## Découpage des données sans fuite

Le découpage `Train/Val/Test` de l'archive d'origine était fait **au niveau des images** : les mêmes
vidéos apparaissaient dans les trois ensembles, ce qui gonfle artificiellement les scores.
On fait donc un découpage **70 / 15 / 15 par identité** : toutes les images d'une personne (réelles et
fakes) vont dans un seul ensemble.

Si `dataset/splits.csv` existe (créé par `preprocessing/split_dataset.py`), il est utilisé tel quel : il
couvre les trois sources du dataset (Celeb-DF, DeepFakeFace, StyleGAN 140k) avec un plafond d'images
par source. Sinon, le découpage Celeb-DF est recalculé ici.
""")

code(r"""
# 5. Découpage par identité
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

def group_of(fname):
    video = re.sub(r"_face_\d+\.\w+$", "", fname)
    return video.split("_")[0] if video.startswith("id") else "yt_" + video

rows = []
for label, cls in enumerate(["real", "fake"]):
    for f in sorted(os.listdir(os.path.join(DATASET_DIR, cls))):
        if f.lower().endswith(".jpg"):
            rows.append({"path": f"{cls}/{f}", "label": label,
                         "video": re.sub(r"_face_\d+\.\w+$", "", f), "group": group_of(f)})
df = pd.DataFrame(rows)
SPLITS_FILE = os.path.join(DATASET_DIR, "splits.csv")
USE_SPLITS_FILE = os.path.exists(SPLITS_FILE)

rng = random.Random(SEED)
assign = {}
for kind in ["id", "yt_"]:
    groups = sorted(g for g in df["group"].unique() if g.startswith(kind))
    sizes = df[df["group"].isin(groups)].groupby("group").size().to_dict()
    rng.shuffle(groups)
    total, filled = sum(sizes.values()), defaultdict(int)
    for g in groups:
        target = min(RATIOS, key=lambda s: filled[s] / (RATIOS[s] * total))
        assign[g] = target
        filled[target] += sizes[g]
df["split"] = df["group"].map(assign)
df["source"] = "celebdf"
if USE_SPLITS_FILE:                       # découpage multi-sources préparé par split_dataset.py
    df = pd.read_csv(SPLITS_FILE)
    df = df[df.split != "unused"].reset_index(drop=True)
    print("Découpage lu dans", SPLITS_FILE)
assert df.groupby("video")["split"].nunique().max() == 1
df.to_csv(os.path.join(OUT_DIR, "splits.csv"), index=False)

split_summary = (df.groupby(["split", "label"]).agg(images=("path", "size"), videos=("video", "nunique"))
                   .reset_index())
print(split_summary.to_string(index=False))
print(df.pivot_table(index=["source", "label"], columns="split", values="path", aggfunc="size", fill_value=0))

def subset(split):
    d = df[df.split == split]
    if MAX_PER_CLASS:
        n = MAX_PER_CLASS if split == "train" else MAX_PER_CLASS // 4
        d = pd.concat([g.sample(min(len(g), n), random_state=SEED) for _, g in d.groupby("label")])
    return d.reset_index(drop=True)

train_df, val_df, test_df = subset("train"), subset("val"), subset("test")
print(f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
""")

code(r"""
# 6. Pipeline de données (OpenCV) + data augmentation
def load_image(rel_path, size=IMG_SIZE):
    img = cv2.imread(os.path.join(DATASET_DIR, rel_path), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype("float32")

def augment(img, rng):
    # Augmentation légère : miroir, recadrage, luminosité / contraste,
    # léger redimensionnement et recompression JPEG (la compression ne doit pas servir d'indice).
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
    def __init__(self, d, training=False, **kw):
        super().__init__(workers=8, use_multiprocessing=False, max_queue_size=16, **kw)
        self.paths, self.labels = d["path"].tolist(), d["label"].to_numpy("float32")
        self.training, self.order = training, np.arange(len(d))
        self.rng = np.random.default_rng(SEED)
        if training: self.rng.shuffle(self.order)
    def __len__(self):
        return math.ceil(len(self.paths) / BATCH_SIZE)
    def __getitem__(self, i):
        ids = self.order[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        r = np.random.default_rng()
        x = np.stack([augment(load_image(self.paths[j]), r) if self.training
                      else load_image(self.paths[j]) for j in ids])
        return x, self.labels[ids]
    def on_epoch_end(self):
        if self.training: self.rng.shuffle(self.order)

train_ds = FaceDataset(train_df, training=True)
val_ds, test_ds = FaceDataset(val_df), FaceDataset(test_df)

# Aperçu : images réelles / fake et leur version augmentée
fig, ax = plt.subplots(2, 6, figsize=(14, 5))
ex = pd.concat([train_df[train_df.label == 0].sample(3, random_state=1),
                train_df[train_df.label == 1].sample(3, random_state=1)])
for c, (_, r) in enumerate(ex.iterrows()):
    im = load_image(r.path)
    ax[0, c].imshow(im.astype("uint8")); ax[0, c].set_title(["REAL", "FAKE"][r.label])
    ax[1, c].imshow(augment(im, np.random.default_rng(c)).astype("uint8")); ax[1, c].set_title("augmentée")
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## Architecture du CNN

* **Extracteur de caractéristiques** : 5 blocs [Conv2D 3×3 → BatchNorm → ReLU] ×2 → MaxPooling 2×2
  (32 → 64 → 128 → 256 → 256 filtres). En entrée, le visage fait 192×192 pixels : assez
  pour garder les artefacts fins des générateurs, qui disparaissent quand on réduit trop l'image. Les premiers blocs détectent des contours et des textures, les
  derniers des motifs plus abstraits (incohérences de peau, de bords du visage, artefacts de fusion).
* **Classifieur** : Flatten → Dropout 0,5 → Dense 256 (ReLU) → Dropout 0,5 → Dense 1 (**Sigmoid**)
  qui donne un score P(fake) entre 0 et 1.
""")

code(r"""
# 7. Modèle
FILTERS = [32, 64, 128, 256, 256]

def build_cnn(img_size=IMG_SIZE):
    inputs = keras.Input((img_size, img_size, 3), name="input")
    x = layers.Rescaling(1.0 / 255, name="rescaling")(inputs)
    for b, filters in enumerate(FILTERS, start=1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"block{b}_conv1")(x)
        x = layers.BatchNormalization(name=f"block{b}_bn1")(x)
        x = layers.Activation("relu", name=f"block{b}_relu1")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"block{b}_conv2")(x)
        x = layers.BatchNormalization(name=f"block{b}_bn2")(x)
        x = layers.Activation("relu", name="last_conv" if b == len(FILTERS) else f"block{b}_relu2")(x)
        x = layers.MaxPooling2D(2, name=f"block{b}_pool")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(0.5, name="dropout1")(x)
    x = layers.Dense(256, activation="relu", name="dense")(x)
    x = layers.Dropout(0.5, name="dropout2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")

model = build_cnn()
model.summary()
FMAP_LAYERS = [f"block{b}_relu2" for b in range(1, len(FILTERS))] + ["last_conv"]
""")

md(r"""
## Journal d'entraînement pour l'interface graphique

Le callback `TrainingRecorder` enregistre dans `training_log.json` :
l'architecture, la loss par batch, les métriques par époque et, **à chaque époque**, un instantané
du réseau : cartes d'activation de chaque bloc, filtres de la 1ʳᵉ couche, distribution des poids,
et prédictions sur des images témoins. `LiveMonitor` affiche la progression dans le notebook.
""")

code(r"""
# 8. Callbacks de visualisation
def to_b64_png(arr_uint8, size=None):
    im = Image.fromarray(arr_uint8)
    if size: im = im.resize((size, size), Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()

def describe_model(m):
    out = []
    for l in m.layers:
        cfg = l.get_config()
        info = {"name": l.name, "type": l.__class__.__name__,
                "output_shape": [int(s) for s in l.output.shape[1:]], "params": int(l.count_params())}
        for k in ("filters", "kernel_size", "pool_size", "units", "rate", "activation", "strides"):
            if k in cfg: info[k] = cfg[k]
        out.append(info)
    return out

def tofloat(v):
    return float(keras.ops.convert_to_numpy(v))

class TrainingRecorder(keras.callbacks.Callback):
    def __init__(self, path, sample_df, n_fmaps=8):
        super().__init__()
        self.path, self.n_fmaps = path, n_fmaps
        self.sample_df = sample_df.reset_index(drop=True)
        self.sx = np.stack([load_image(p) for p in self.sample_df.path])

    def on_train_begin(self, logs=None):
        self.act_model = keras.Model(self.model.inputs, [self.model.get_layer(n).output
                                                         for n in FMAP_LAYERS + ["dense"]])
        self.last_save, self.t_train = 0.0, time.time()
        self.steps = len(train_ds)
        self.log = {
            "model": {"name": self.model.name, "input_shape": [IMG_SIZE, IMG_SIZE, 3],
                      "total_params": int(self.model.count_params()), "layers": describe_model(self.model)},
            "config": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                       "img_size": IMG_SIZE, "optimizer": "Adam", "loss": "binary_crossentropy",
                       "steps_per_epoch": self.steps, "backend": keras.backend.backend()},
            "dataset": {"summary": split_summary.to_dict("records"),
                        "used": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}},
            "samples": [{"image": to_b64_png(x.astype("uint8")), "label": int(l), "path": p}
                        for x, l, p in zip(self.sx, self.sample_df.label, self.sample_df.path)],
            "fmap_layers": FMAP_LAYERS, "batches": [], "epochs": [], "snapshots": [],
        }
        self.epoch = 0
        self.snapshot(0)

    def snapshot(self, epoch):
        acts = [keras.ops.convert_to_numpy(a) for a in self.act_model(self.sx[:2], training=False)]
        dense_act, acts = acts[-1], acts[:-1]
        fmaps = {}
        for name, a in zip(FMAP_LAYERS, acts):
            per_sample = []
            for s in range(a.shape[0]):
                imgs = []
                for c in range(min(self.n_fmaps, a.shape[-1])):
                    ch = a[s, :, :, c]
                    ch = (255 * (ch - ch.min()) / (np.ptp(ch) + 1e-8)).astype("uint8")
                    imgs.append(to_b64_png(ch, size=64))
                per_sample.append(imgs)
            fmaps[name] = per_sample
        w = self.model.get_layer("block1_conv1").get_weights()[0]           # (3, 3, 3, 32)
        filters = []
        for k in range(w.shape[-1]):
            f = w[..., k]; f = (f - f.min()) / (np.ptp(f) + 1e-8)
            filters.append(np.round(f, 3).tolist())
        hists = {}
        for l in self.model.layers:
            if l.__class__.__name__ in ("Conv2D", "Dense"):
                k = l.get_weights()[0].ravel()
                counts, edges = np.histogram(k, bins=40)
                hists[l.name] = {"counts": counts.tolist(), "min": float(edges[0]), "max": float(edges[-1]),
                                 "mean": float(k.mean()), "std": float(k.std())}
        preds = keras.ops.convert_to_numpy(self.model(self.sx, training=False)).ravel()
        self.log["snapshots"].append({"epoch": epoch, "fmaps": fmaps, "filters": filters,
                                      "weights": hists, "predictions": np.round(preds, 4).tolist(),
                                      "network": self.network_view(acts, dense_act, preds)})

    def network_view(self, acts, dense_act, preds, n=8, nd=16):
        # Vue "neurones" : n canaux par bloc, nd neurones denses, 1 sortie.
        # Arêtes = poids réels (somme du noyau entre 2 neurones, signée), activations = moyenne du canal.
        W = lambda name: self.model.get_layer(name).get_weights()[0]
        r = lambda a: np.round(np.asarray(a, dtype="float64"), 5).tolist()
        edges = [r(W("block1_conv1")[:, :, :, :n].sum(axis=(0, 1)))]                # RGB -> bloc 1  (3 x n)
        for b in range(2, len(FILTERS) + 1):
            edges.append(r(W(f"block{b}_conv1")[:, :, :n, :n].sum(axis=(0, 1))))   # bloc b-1 -> bloc b (n x n)
        kd = W("dense")                                                            # (6*6*256, 256)
        c4 = acts[-1].shape[-1]
        kd = kd.reshape(-1, c4, kd.shape[-1])                                      # (64, 256, 256)
        edges.append(r(kd[:, :n, :nd].sum(axis=0)))                                # dernier bloc -> dense (n x nd)
        edges.append(r(W("output")[:nd, 0]))                                       # dense -> sortie (nd)
        return {"edges": edges,
                "rgb": r(self.sx[:2].mean(axis=(1, 2)) / 255.0),                   # (2, 3)
                "chan": [r(a[:, :, :, :n].mean(axis=(1, 2))) for a in acts],       # 4 x (2, n)
                "dense": r(dense_act[:, :nd]),                                     # (2, nd)
                "dense_max": r(dense_act.max(axis=1)),                             # (2,)
                "output": r(preds[:2])}

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch, self.t0 = epoch, time.time()

    def on_train_batch_end(self, batch, logs=None):
        if batch % LOG_EVERY == 0 or batch == self.steps - 1:
            self.log["batches"].append({"epoch": self.epoch, "step": batch,
                                        "global_step": self.epoch * self.steps + batch,
                                        "loss": float(logs["loss"]), "accuracy": float(logs["accuracy"])})
        if time.time() - self.last_save > LIVE_SAVE_S:      # suivi en direct par l'interface
            self.set_live("training", step=batch + 1, loss=float(logs["loss"]), accuracy=float(logs["accuracy"]))
            self.save()

    def set_live(self, status, **kw):
        done = [e["time_s"] for e in self.log["epochs"]]
        self.log["live"] = {"status": status, "epoch": self.epoch + 1, "epochs": EPOCHS, "steps": self.steps,
                            "updated": time.time(), "elapsed_s": round(time.time() - self.t_train),
                            "epoch_elapsed_s": round(time.time() - self.t0) if hasattr(self, "t0") else 0,
                            "avg_epoch_s": round(sum(done) / len(done)) if done else None, **kw}

    def on_train_end(self, logs=None):
        self.set_live("evaluating")
        self.save()

    def on_epoch_end(self, epoch, logs=None):
        rec = {"epoch": epoch + 1, "time_s": round(time.time() - self.t0, 1),
               "learning_rate": tofloat(self.model.optimizer.learning_rate)}
        rec.update({k: float(v) for k, v in logs.items() if k != "learning_rate"})
        self.log["epochs"].append(rec)
        self.snapshot(epoch + 1)
        self.set_live("training", step=self.steps, loss=rec["loss"], accuracy=rec["accuracy"])
        self.save()

    def save(self):
        # écriture atomique : l'interface ne lit jamais un fichier à moitié écrit
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.log, f)
        for _ in range(20):
            try:
                os.replace(tmp, self.path); break
            except PermissionError:      # Windows : fichier en cours de lecture
                time.sleep(0.1)
        self.last_save = time.time()

class LiveMonitor(keras.callbacks.Callback):
    # Affiche les courbes d'apprentissage en direct dans le notebook
    def __init__(self, recorder):
        super().__init__(); self.rec = recorder
    def on_epoch_end(self, epoch, logs=None):
        try:
            from IPython.display import clear_output, display
        except ImportError:
            return
        E = self.rec.log["epochs"]
        if not E: return
        clear_output(wait=True)
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
        b = self.rec.log["batches"]
        ax[0].plot([x["global_step"] / self.rec.steps for x in b], [x["loss"] for x in b], lw=1)
        ax[0].set_title("Loss par batch (moyenne glissante)"); ax[0].set_xlabel("époque")
        for a, k, t in zip(ax[1:], ["loss", "accuracy", "auc"], ["Loss", "Accuracy", "ROC-AUC"]):
            a.plot([e["epoch"] for e in E], [e[k] for e in E], "o-", label="train")
            a.plot([e["epoch"] for e in E], [e["val_" + k] for e in E], "o-", label="validation")
            a.set_title(t); a.set_xlabel("époque"); a.legend(); a.grid(alpha=.3)
        plt.tight_layout(); display(fig); plt.close(fig)
        e = E[-1]
        print(f"Époque {e['epoch']}/{EPOCHS}  loss={e['loss']:.4f}  val_loss={e['val_loss']:.4f}  "
              f"val_acc={e['val_accuracy']:.4f}  val_auc={e['val_auc']:.4f}  lr={e['learning_rate']:.1e}  "
              f"({e['time_s']:.0f} s)")
""")

code(r"""
# 9. Entraînement
# Exemples suivis par /network : un visage de validation par source, réel et fake en alternance
# (le 1er réel et le 1er fake servent aux cartes d'activation et à la vue « neurones »).
# Changez SAMPLE_SEED pour tirer d'autres visages.
SAMPLE_SEED = int(os.environ.get("SAMPLE_SEED", 3))
SAMPLE_PLAN = [("celebdf", 0), ("celebdf", 1), ("dff-wiki", 0), ("dff-t2i", 1), ("stylegan", 0),
               ("stylegan", 1), ("celebdf", 0), ("dff-inp", 1), ("dff-wiki", 0), ("dff-ins", 1)]
picked = []
for k, (src, lab) in enumerate(SAMPLE_PLAN):
    pool = val_df[(val_df.source == src) & (val_df.label == lab) & ~val_df.path.isin(picked)]
    if pool.empty:                       # source absente (ex. Celeb-DF seul) : n'importe quelle image de cette classe
        pool = val_df[(val_df.label == lab) & ~val_df.path.isin(picked)]
    picked.append(pool.sample(1, random_state=SAMPLE_SEED + k).path.iloc[0])
sample_df = val_df.set_index("path").loc[picked].reset_index()
LOG_PATH = os.path.join(STATIC_DIR, "training_log.json")   # lu par la page /network
MODEL_PATH = os.path.join(MODEL_DIR, "cnn.keras")          # utilisé par l'application web

recorder = TrainingRecorder(LOG_PATH, sample_df)
model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE, clipnorm=1.0), loss="binary_crossentropy",
              metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc"),
                       keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")])
callbacks = [
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
    recorder,
    LiveMonitor(recorder),
    keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_auc", mode="max", save_best_only=True, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=PATIENCE,
                                  restore_best_weights=True, verbose=1),
]
t_start = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)
print(f"Entraînement terminé en {(time.time() - t_start) / 60:.1f} min")
""")

code(r"""
# 10. Courbes d'apprentissage
E = recorder.log["epochs"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, k, t in zip(ax, ["loss", "accuracy", "auc"], ["Loss (entropie croisée binaire)", "Accuracy", "ROC-AUC"]):
    a.plot([e["epoch"] for e in E], [e[k] for e in E], "o-", label="train")
    a.plot([e["epoch"] for e in E], [e["val_" + k] for e in E], "o-", label="validation")
    a.set_title(t); a.set_xlabel("époque"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "learning_curves.png"), dpi=120); plt.show()
""")

md("## Évaluation sur le jeu de test indépendant")

code(r"""
# 11. Métriques sur le test (meilleur modèle restauré par l'early stopping)
def metrics_of(y, s, thr=0.5):
    p = (s >= thr).astype(int)
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p),
            "recall": recall_score(y, p), "f1": f1_score(y, p), "roc_auc": roc_auc_score(y, s),
            "confusion_matrix": confusion_matrix(y, p).tolist()}

score = model.predict(test_ds, verbose=1).ravel()
y = test_df.label.to_numpy()
test_df["score_fake"] = score
test_df.to_csv(os.path.join(OUT_DIR, "predictions_test.csv"), index=False)
frame = metrics_of(y, score)
vid = test_df.groupby("video").agg(label=("label", "first"), score=("score_fake", "mean"))
video = metrics_of(vid.label.to_numpy(), vid.score.to_numpy())
print(classification_report(y, (score >= .5).astype(int), target_names=["real", "fake"], digits=4))
print("Niveau vidéo :", {k: round(v, 4) for k, v in video.items() if k != "confusion_matrix"})

fpr, tpr, _ = roc_curve(y, score)
idx = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
# Résultats par source : quels types de deepfakes le modèle détecte-t-il ?
SOURCE_NAMES = {"celebdf": "Celeb-DF (face swap vidéo)", "dff-wiki": "IMDB-WIKI (photos réelles)",
                "dff-t2i": "Stable Diffusion (texte → image)", "dff-inp": "Stable Diffusion (inpainting)",
                "dff-ins": "InsightFace (face swap)", "stylegan": "StyleGAN / FFHQ",
                "dfy-real": "COCO (photos réelles)", "dfy-sd21": "Stable Diffusion 2.1", "dfy-sdxl": "SDXL",
                "dfy-sd3": "Stable Diffusion 3", "dfy-dalle3": "DALL-E 3", "dfy-mj": "Midjourney v6",
                "sdxl-faces": "SDXL (portraits)"}
by_source = []
for (src, lab), g in test_df.groupby(["source", "label"]):
    pred = (g.score_fake >= .5).astype(int)
    by_source.append({"source": src, "name": SOURCE_NAMES.get(src, src), "label": int(lab), "n": len(g),
                      "accuracy": float((pred == lab).mean()), "mean_score": float(g.score_fake.mean())})
    print(f"{SOURCE_NAMES.get(src, src):35s} {['réel','fake'][lab]:5s} n={len(g):6d}  "
          f"correct={(pred == lab).mean():.1%}  P(fake) moyen={g.score_fake.mean():.3f}")

recorder.log["test"] = {"frame_level": frame, "video_level": video, "n_images": len(test_df),
                        "n_videos": len(vid), "by_source": by_source,
                        "roc": {"fpr": np.round(fpr[idx], 4).tolist(), "tpr": np.round(tpr[idx], 4).tolist()}}

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
cm = np.array(frame["confusion_matrix"])
ax[0].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax[0].text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
ax[0].set_xticks([0, 1], ["real", "fake"]); ax[0].set_yticks([0, 1], ["real", "fake"])
ax[0].set_xlabel("Prédit"); ax[0].set_ylabel("Réel"); ax[0].set_title("Matrice de confusion")
ax[1].plot(fpr, tpr, label=f"AUC = {frame['roc_auc']:.3f}"); ax[1].plot([0, 1], [0, 1], "--", c="gray")
ax[1].set_xlabel("Taux de faux positifs"); ax[1].set_ylabel("Taux de vrais positifs")
ax[1].set_title("Courbe ROC"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "test_results.png"), dpi=120); plt.show()
""")

code(r"""
# 12. Grad-CAM : régions qui influencent le score « fake »
grad_model = keras.Model(model.inputs, [model.get_layer("last_conv").output, model.output])

def gradcam(img):
    x = img[None].astype("float32")
    if keras.backend.backend() == "tensorflow":
        with tf.GradientTape() as tape:
            conv, pred = grad_model(x)
            s = pred[:, 0]
        grads = tape.gradient(s, conv).numpy(); conv = conv.numpy(); p = float(pred[0, 0])
    else:  # backend torch (exécution locale)
        import torch
        with torch.enable_grad():
            conv, pred = grad_model(keras.ops.convert_to_tensor(x))
            grads = torch.autograd.grad(pred[:, 0].sum(), conv)[0].cpu().numpy()
        conv, p = conv.detach().cpu().numpy(), float(pred[0, 0])
    cam = np.maximum((conv[0] * grads[0].mean(axis=(0, 1))).sum(-1), 0)
    return cam / (cam.max() + 1e-8), p

def overlay(img_u8, cam, alpha=0.4):
    c = cv2.applyColorMap((cv2.resize(cam, img_u8.shape[:2][::-1]) * 255).astype("uint8"), cv2.COLORMAP_JET)
    return (img_u8 * (1 - alpha) + cv2.cvtColor(c, cv2.COLOR_BGR2RGB) * alpha).astype("uint8")

gc_df = pd.concat([test_df[test_df.label == 0].sample(4, random_state=5),
                   test_df[test_df.label == 1].sample(4, random_state=5)])
fig, ax = plt.subplots(2, 8, figsize=(20, 5.5))
recorder.log["gradcam"] = []
for c, (_, r) in enumerate(gc_df.iterrows()):
    im = load_image(r.path); cam, p = gradcam(im); ov = overlay(im.astype("uint8"), cam)
    ax[0, c].imshow(im.astype("uint8")); ax[0, c].set_title(f"{['REAL','FAKE'][r.label]}  P(fake)={p:.2f}", fontsize=9)
    ax[1, c].imshow(ov)
    recorder.log["gradcam"].append({"image": to_b64_png(im.astype("uint8")), "cam": to_b64_png(ov),
                                    "label": int(r.label), "score": round(p, 4)})
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "gradcam.png"), dpi=100); plt.show()

recorder.log["training_time_min"] = round((time.time() - t_start) / 60, 1)
recorder.log["live"] = {"status": "done", "updated": time.time()}
recorder.save()
print("Journal enregistré :", LOG_PATH, f"({os.path.getsize(LOG_PATH) / 1e6:.1f} Mo)")
""")

md(r"""
## Récupérer les résultats

Les sorties sont dans `MyDrive/Deepfake-Detection/`, à la même place que dans le projet local.
Copiez-les dans `Deepfake-Detection/` sur votre PC :

| Fichier (Drive → projet local) | Utilisation |
|---|---|
| `models/trained_model/cnn.keras` | `python webapp/app.py --model cnn` (analyse d'image) |
| `webapp/static/training_log.json` | page **/network** de l'application |
| `training/results/cnn_colab/` | figures et métriques pour le rapport |

La page `/network` permet aussi de charger directement un `training_log.json` avec le bouton « Charger un journal ».
""")

code(r"""
# 13. (Optionnel) téléchargement direct
if IN_COLAB:
    from google.colab import files
    files.download(MODEL_PATH)
    files.download(LOG_PATH)
""")


def build():
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "metadata": {}, "id": f"cell{i}",
                "source": [l + "\n" for l in src.split("\n")]}
        cell["source"][-1] = cell["source"][-1].rstrip("\n")
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    out = Path(__file__).with_name("train_cnn_colab.ipynb")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    build()
