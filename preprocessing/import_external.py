"""Import external deepfake datasets into dataset/real and dataset/fake.

Sources (downloaded from Hugging Face into a folder outside the project):
  * DeepFakeFace (OpenRL/DeepFakeFace): wiki.zip (real, IMDB-WIKI), text2img.zip
    (Stable Diffusion 1.5), inpainting.zip (SD inpainting), insight.zip (InsightFace swap)
  * 140k Real and Fake Faces (TheKernel01/140k-Real-and-Fake-Faces): FFHQ real + StyleGAN fake

DeepFakeFace images are full photos: the face is detected and cropped exactly like
the web app does at inference (OpenCV + margin), then resized to 256x256 like the
Celeb-DF crops. The DFF fakes were all produced as 512x512 images (the original photo
stretched to a square), so the real photos get the same 512x512 resize first: real and
fake then go through identical geometry and the model cannot use "stretched face" as
a shortcut. Images without a detectable face are skipped.
StyleGAN/FFHQ images are already aligned face crops: only resized.

Every image is saved with a source prefix so the split and the evaluation can tell
the sources apart:
  dff-<kind>_<personid>_<n>.jpg      kind = wiki | t2i | inp | ins
  sg-<split>_<n>.jpg                 split = train | validation | test (kept as provided)

    python preprocessing/import_external.py --src C:/Users/.../downloads
"""
import argparse
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import cv2
import numpy as np

from config import DATASET_DIR
from preprocessing.face_detection import FaceDetector, crop_face

SIZE = 256
DFF = {"wiki": ("wiki", "real"), "text2img": ("t2i", "fake"),
       "inpainting": ("inp", "fake"), "insight": ("ins", "fake")}


def save(img_bgr, path):
    h, w = img_bgr.shape[:2]
    if h != w:                                   # centre square crop
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        img_bgr = img_bgr[y:y + s, x:x + s]
    img_bgr = cv2.resize(img_bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


_detector = None


def _dff_worker(args):
    """Process one chunk of zip members (runs in a worker process)."""
    global _detector
    zpath, kind, cls, names = args
    _detector = _detector or FaceDetector()
    done = skipped = 0
    with zipfile.ZipFile(zpath) as z:
        for name in names:
            base = Path(name).name
            person = base.split("_")[0]                              # IMDB-WIKI person id
            out = DATASET_DIR / cls / f"dff-{kind}_{person}_{Path(base).stem.replace('_', '-')}.jpg"
            if out.exists():
                done += 1; continue
            img = decode(z.read(name))
            if img is None:
                skipped += 1; continue
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)  # same geometry as the fakes
            boxes = _detector.detect(img, max_faces=1)
            if not boxes:
                skipped += 1; continue
            face = crop_face(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), boxes[0])
            save(cv2.cvtColor(face, cv2.COLOR_RGB2BGR), out)
            done += 1
    return done, skipped


def import_dff(src, workers=8):
    for zname, (kind, cls) in DFF.items():
        zpath = src / "dff" / f"{zname}.zip"
        if not zpath.exists():
            print("missing", zpath); continue
        with zipfile.ZipFile(zpath) as z:
            names = [m.filename for m in z.infolist()
                     if not m.is_dir() and m.filename.lower().endswith((".jpg", ".jpeg", ".png"))]
        chunks = [(str(zpath), kind, cls, names[i:i + 500]) for i in range(0, len(names), 500)]
        with Pool(workers) as pool:
            res = pool.map(_dff_worker, chunks)
        print(f"DeepFakeFace {zname:10s} -> dataset/{cls}: {sum(r[0] for r in res)} images, "
              f"{sum(r[1] for r in res)} skipped (no face)", flush=True)


def import_sg(src):
    import pyarrow.parquet as pq
    counts = {}
    for f in sorted((src / "sg140k").glob("*.parquet")):
        split = f.name.split("-")[0]                              # train | validation | test
        t = pq.read_table(f, columns=["image", "label"])
        imgs, labels = t.column("image").to_pylist(), t.column("label").to_pylist()
        part = f.stem.split("-")[1]
        for i, (im, lab) in enumerate(zip(imgs, labels)):
            cls = "fake" if lab == 1 else "real"
            out = DATASET_DIR / cls / f"sg-{split}_{part}{i:05d}.jpg"
            counts[(split, cls)] = counts.get((split, cls), 0) + 1
            if out.exists():
                continue
            img = decode(im["bytes"])
            if img is not None:
                save(img, out)
        print("done", f.name)
    for k, v in sorted(counts.items()):
        print(f"140k {k[0]:10s} {k[1]}: {v}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="folder containing dff/*.zip and sg140k/*.parquet")
    p.add_argument("--only", choices=["dff", "sg"], default=None)
    a = p.parse_args()
    src = Path(a.src)
    if a.only in (None, "dff"):
        import_dff(src)
    if a.only in (None, "sg"):
        import_sg(src)
