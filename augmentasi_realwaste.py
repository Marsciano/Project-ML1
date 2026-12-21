import random, shutil, zipfile
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps

ZIP_PATH = "realwaste.zip"
OUT = Path("dataset")
TARGET_TRAIN = 650          # 9 kelas x 650 = 5850 gambar train
KELAS = ["Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
         "Paper", "Plastic", "Textile Trash", "Vegetation"]
random.seed(42)

def augmentasi(img):
    if random.random() < 0.5:                       # flip horizontal
        img = ImageOps.mirror(img)
    w, h = img.size
    img = img.rotate(random.uniform(-20, 20), resample=Image.BILINEAR)
    s = random.uniform(0.80, 0.95)                  # zoom (crop)
    cw, ch = int(w * s), int(h * s)
    x, y = random.randint(0, w - cw), random.randint(0, h - ch)
    img = img.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BILINEAR)
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
    return ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))

if OUT.exists():
    raise SystemExit("Folder 'dataset' sudah ada. Hapus dulu sebelum menjalankan ulang.")
zipfile.ZipFile(ZIP_PATH).extractall("raw")

total = 0
for kelas in KELAS:
    folder = next(p for p in Path("raw").rglob(kelas) if p.is_dir())
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.shuffle(files)
    n = round(len(files) * 0.15)                    # 15% test, 15% val
    split = {"test": files[:n], "val": files[n:2 * n], "train": files[2 * n:]}

    for nama, daftar in split.items():
        tujuan = OUT / nama / kelas
        tujuan.mkdir(parents=True)
        for f in daftar:
            shutil.copy(f, tujuan / f.name)

    train = split["train"]                          # augmentasi hanya data train
    for i in range(max(0, TARGET_TRAIN - len(train))):
        f = train[i % len(train)]
        with Image.open(f) as im:
            augmentasi(im.convert("RGB")).save(OUT / "train" / kelas / f"aug_{i}_{f.stem}.jpg", quality=95)

    jumlah = {s: len(list((OUT / s / kelas).iterdir())) for s in split}
    total += sum(jumlah.values())
    print(f"{kelas:22s} {jumlah}")

print("Total gambar:", total)