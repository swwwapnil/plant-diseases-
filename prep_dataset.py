import os, shutil, random
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import imagehash

# ========== YOU MAY EDIT THESE ==========

SRC_ROOT       = Path("dataset")          # your current dataset
OUT_ROOT       = Path("dataset_clean")    # new cleaned dataset
CROPS          = ["Tomato", "Potato", "Pepper"]   # add more if needed
ALLOWED_EXT    = {".jpg", ".jpeg", ".png", ".webp"}

# Balancing: cap max items per class (None = no cap).
# Start with 2000 or 1500 per class to reduce imbalance.
MAX_PER_CLASS  = 2000

# Drop tiny images (avoid noise). Set to None to keep everything.
REMOVE_SMALL   = (64, 64)

# If you want ready-made /train and /val folders, set True.
DO_TRAIN_VAL_SPLIT = False
VAL_SPLIT      = 0.2
SEED           = 42

# ========================================

random.seed(SEED)

def safe_mkdir(p: Path): p.mkdir(parents=True, exist_ok=True)

def list_images(root: Path):
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in ALLOWED_EXT:
            yield f

def is_valid_image(path: Path):
    try:
        with Image.open(path) as im: im.verify()
        with Image.open(path) as im2:
            if REMOVE_SMALL:
                w,h = im2.size
                if w < REMOVE_SMALL[0] or h < REMOVE_SMALL[1]:
                    return False
        return True
    except (UnidentifiedImageError, OSError):
        return False

def dedupe_by_phash(files):
    """Remove near-duplicates within the same class using perceptual hash."""
    seen = []
    keep = []
    for f in files:
        try:
            with Image.open(f) as im:
                h = imagehash.phash(im)
        except Exception:
            continue
        if any((h - hh) <= 3 for hh in seen):   # distance <=3 considered near-duplicate
            continue
        seen.append(h)
        keep.append(f)
    return keep

def infer_crop_from_folder(cls_name: str):
    """Find which crop a disease folder belongs to by prefix (Tomato___, Potato___, Pepper__bell___)."""
    for c in CROPS:
        if cls_name.startswith(c):
            return c
    return None

def copy_files(files, dst_dir: Path):
    safe_mkdir(dst_dir)
    for i, src in enumerate(files):
        dst = dst_dir / f"{src.stem}_{i}{src.suffix.lower()}"
        shutil.copy2(src, dst)

def build_crop_cls():
    """Create dataset_clean/crop_cls/{Tomato,Potato,Pepper} by merging all diseases of each crop."""
    print("== Building Stage-1 crop_cls ==")
    base = OUT_ROOT / "crop_cls"
    for c in CROPS: safe_mkdir(base / c)

    for cls_dir in [p for p in SRC_ROOT.iterdir() if p.is_dir()]:
        crop = infer_crop_from_folder(cls_dir.name)
        if crop is None: 
            print(f"Skipping (unknown crop): {cls_dir.name}")
            continue
        imgs = [p for p in list_images(cls_dir) if is_valid_image(p)]
        imgs = dedupe_by_phash(imgs)
        if MAX_PER_CLASS and len(imgs) > MAX_PER_CLASS:
            imgs = random.sample(imgs, MAX_PER_CLASS)
        copy_files(imgs, base / crop)

    # Summary
    for c in CROPS:
        n = sum(1 for _ in list_images(base / c))
        print(f"  [crop_cls] {c}: {n} images")

def build_per_crop_disease():
    """Create per-crop disease datasets (keep disease names as classes)."""
    print("== Building Stage-2 per-crop disease datasets ==")
    map_root = {c: OUT_ROOT / f"{c.lower()}_diseases" for c in CROPS}
    for p in map_root.values(): safe_mkdir(p)

    for cls_dir in [p for p in SRC_ROOT.iterdir() if p.is_dir()]:
        crop = infer_crop_from_folder(cls_dir.name)
        if crop is None:
            print(f"Skipping (unknown crop): {cls_dir.name}")
            continue
        imgs = [p for p in list_images(cls_dir) if is_valid_image(p)]
        imgs = dedupe_by_phash(imgs)
        if MAX_PER_CLASS and len(imgs) > MAX_PER_CLASS:
            imgs = random.sample(imgs, MAX_PER_CLASS)
        copy_files(imgs, map_root[crop] / cls_dir.name)

    # Summary
    for crop, root in map_root.items():
        total = 0
        print(f"[{crop}] classes:")
        for cls in sorted([p for p in root.iterdir() if p.is_dir()]):
            n = sum(1 for _ in list_images(cls))
            print(f"  - {cls.name}: {n}")
            total += n
        print(f"  Total: {total}")

def make_train_val_splits():
    """Optional: move files into /train and /val subfolders per class."""
    if not DO_TRAIN_VAL_SPLIT:
        print("Skip train/val split (DO_TRAIN_VAL_SPLIT=False).")
        return
    print("== Creating train/val splits ==")
    import random; random.seed(SEED)

    def split_folder(root: Path):
        classes = [p for p in root.iterdir() if p.is_dir()]
        for cls in classes:
            files = list(cls.glob("*"))
            random.shuffle(files)
            n_val = int(len(files) * VAL_SPLIT)
            val = files[:n_val]; train = files[n_val:]
            tdir = root / "train" / cls.name; vdir = root / "val" / cls.name
            safe_mkdir(tdir); safe_mkdir(vdir)
            for f in train: shutil.move(str(f), str(tdir / f.name))
            for f in val:   shutil.move(str(f), str(vdir / f.name))
        # remove empty class dirs at root (optional)

    # Apply only to per-crop datasets (crop_cls can use validation_split in Keras)
    for crop in CROPS:
        root = OUT_ROOT / f"{crop.lower()}_diseases"
        if root.exists(): split_folder(root)

def main():
    if not SRC_ROOT.exists():
        raise SystemExit(f"Source dataset not found: {SRC_ROOT}")
    if OUT_ROOT.exists():
        print("Removing previous dataset_clean ...")
        shutil.rmtree(OUT_ROOT)
    safe_mkdir(OUT_ROOT)

    build_crop_cls()
    build_per_crop_disease()
    make_train_val_splits()
    print("\n✅ Done. Clean dataset at:", OUT_ROOT.resolve())

if __name__ == "__main__":
    main()
