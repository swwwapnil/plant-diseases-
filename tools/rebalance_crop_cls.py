# tools/rebalance_crop_cls.py
from pathlib import Path
import random, shutil

ROOT = Path("dataset_clean/crop_cls")
OUT  = Path("dataset_clean/crop_cls_balanced")
SEED = 42

random.seed(SEED)

def list_files(p: Path):
    return [f for f in p.glob("*") if f.is_file()]

def main():
    crops = [d for d in ROOT.iterdir() if d.is_dir()]
    counts = {c.name: len(list_files(c)) for c in crops}
    print("Current per-crop counts:", counts)

    target = min(counts.values())  # balance to smallest
    print("Balancing to:", target, "per crop")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    for c in crops:
        files = list_files(c)
        random.shuffle(files)
        keep = files[:target]
        dst = OUT / c.name
        dst.mkdir(parents=True)
        for f in keep:
            shutil.copy2(f, dst / f.name)

    print("✅ Done. Balanced crop data in:", OUT.resolve())

if __name__ == "__main__":
    main()
