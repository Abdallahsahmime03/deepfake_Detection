"""Build a leakage-free Train / Val / Test split (70 / 15 / 15).

The split shipped with the original archive (Train/Val/Test) was done at frame
level: every Test/Val video also appeared in Train, which inflates test scores.
All images are therefore stored in dataset/real and dataset/fake and
re-split here at the *identity* level, as required by the specification:

  * Celeb-real  "id9_0005_face_3.jpg"      -> group "id9"
  * Celeb-fake  "id0_id16_0000_face_0.jpg" -> group "id0"  (target identity / source video)
  * YouTube-real "00000_face_0.jpg"        -> group "yt_00000" (one video, unknown identity)

All frames of a group go to the same split, so no source video and no target
identity is shared between train, validation and test.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
import re
import random
from collections import defaultdict

import pandas as pd

from config import DATASET_DIR, SPLITS_CSV, SEED

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Maximum number of images used per (source, class), to keep training time reasonable
# on a laptop GPU. Images above the cap are marked split="unused" (still on disk).
CAPS = {
    ("celebdf", 0): 26000, ("celebdf", 1): 20000,     # more real Celeb-DF faces (weakest class before)
    ("dff-wiki", 0): 30000,                           # all ~19k real DFF faces
    ("dff-t2i", 1): 6500, ("dff-inp", 1): 12000, ("dff-ins", 1): 12000,   # more of the subtle fakes
    ("stylegan", 0): 15000, ("stylegan", 1): 15000,   # easy source: fewer images needed
}


def source_of(filename: str) -> str:
    if filename.startswith("dff-"):
        return filename.split("_")[0]                   # dff-wiki | dff-t2i | dff-inp | dff-ins
    if filename.startswith("sg-"):
        return "stylegan"
    return "celebdf"


def video_of(filename: str) -> str:
    if filename.startswith(("dff-", "sg-")):
        return filename.rsplit(".", 1)[0]               # single images: one "video" per image
    return re.sub(r"_face_\d+\.\w+$", "", filename)


def group_of(filename: str) -> str:
    """Unit that must not be split across train/val/test."""
    if filename.startswith("dff-"):
        return "dff_" + filename.split("_")[1]          # IMDB-WIKI person (real + its fakes)
    if filename.startswith("sg-"):
        return filename.rsplit(".", 1)[0]               # split already provided by the dataset
    video = re.sub(r"_face_\d+\.\w+$", "", filename)
    if video.startswith("id"):
        return video.split("_")[0]                      # celebrity identity (target identity for fakes)
    return "yt_" + video                                # YouTube-real video


def main():
    rows = []
    for label, cls in enumerate(["real", "fake"]):
        for f in sorted((DATASET_DIR / cls).glob("*.jpg")):
            rows.append({"path": f"{cls}/{f.name}", "label": label, "source": source_of(f.name),
                         "video": video_of(f.name), "group": group_of(f.name)})
    df = pd.DataFrame(rows)

    # Identity-level split, done separately for each kind of group so that every
    # source is represented in every split.
    rng = random.Random(SEED)
    assign = {}
    for kind in ["id", "yt_", "dff_"]:
        groups = sorted(g for g in df["group"].unique() if g.startswith(kind))
        sizes = df[df["group"].isin(groups)].groupby("group").size().to_dict()
        rng.shuffle(groups)
        total = sum(sizes.values())
        filled = defaultdict(int)
        for g in groups:
            # put the group in the split furthest below its target
            target = min(RATIOS, key=lambda s: filled[s] / (RATIOS[s] * total))
            assign[g] = target
            filled[target] += sizes[g]
    df["split"] = df["group"].map(assign)
    sg = df["source"] == "stylegan"                     # 140k: keep the provided split
    df.loc[sg, "split"] = df.loc[sg, "path"].str.extract(r"sg-(\w+?)_")[0].replace({"validation": "val"})

    # Per-source caps (random sample, so split proportions are preserved)
    keep = []
    for (src, lab), g in df.groupby(["source", "label"]):
        cap = CAPS.get((src, lab))
        keep.append(g if cap is None or len(g) <= cap else g.sample(cap, random_state=SEED))
    used = pd.concat(keep).index
    df.loc[~df.index.isin(used), "split"] = "unused"

    df.to_csv(SPLITS_CSV, index=False)
    print(f"Saved {len(df)} images to {SPLITS_CSV}  (used: {(df.split != 'unused').sum()})")
    print(df[df.split != "unused"].pivot_table(index=["source", "label"], columns="split", values="path",
                                               aggfunc="size", fill_value=0))
    # sanity check: no group / video in two splits (ignoring unused images)
    u = df[df.split != "unused"]
    assert u.groupby("group")["split"].nunique().max() == 1
    assert u.groupby("video")["split"].nunique().max() == 1
    print("OK: no identity or video shared between splits.")


if __name__ == "__main__":
    main()
