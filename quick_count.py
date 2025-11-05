from pathlib import Path

def count(root):
    root = Path(root)
    for cls in sorted(p for p in root.iterdir() if p.is_dir()):
        n = sum(1 for _ in cls.rglob("*") if _.is_file())
        print(f"{cls.name:35}  {n}")

print("== crop_cls =="); count("dataset_clean/crop_cls")
print("\n== tomato_diseases =="); count("dataset_clean/tomato_diseases")
print("\n== potato_diseases =="); count("dataset_clean/potato_diseases")
print("\n== pepper_diseases =="); count("dataset_clean/pepper_diseases")
