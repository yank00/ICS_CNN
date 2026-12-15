"""
Крок 1. Генерація «сирого» датасету SynthSteel-6-raw - так, як дані приходили б з лінії контролю якості:
кадри з трьох камер в одній папці + таблиця розмітки від чотирьох операторів.

Навмисно додані проблеми реальних даних:
  - дисбаланс класів, помилки в мітках (оператор A3 помиляється частіше);
  - дублікати та майже-дублікати, частина з різними мітками;
  - пошкоджені файли, порожні кадри, інший розмір, RGB замість сірого;
  - темніша й розмита камера cam3;
  - різні написання класів, порожні мітки, різні формати дат, кома в числах, викиди.

_truth/ground_truth.csv - справжні класи і внесені проблеми. Його НЕ використовують ні EDA, ні очистка,
він потрібен лише щоб перевірити, скільки проблем очистка знайшла.

Запуск:  python 1_generate_raw_data.py
"""
import argparse
import io
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from src.synthetic import CLASSES, make_sample

COUNTS = {"normal": 2600, "scratch": 1000, "crack": 250, "inclusion": 450, "pitting": 800, "patches": 700}
CONFUSABLE = {"normal": ["patches", "pitting"], "scratch": ["crack"], "crack": ["scratch", "inclusion"],
              "inclusion": ["crack", "pitting"], "pitting": ["inclusion", "normal"], "patches": ["normal"]}
SPELLINGS = {
    "normal": ["normal", "normal", "normal", "Normal", "OK", "ok", "no_defect", "без дефекту", "normal "],
    "scratch": ["scratch", "scratch", "scratch", "Scratch", "SCRATCH", " scratch", "scratches", "подряпина"],
    "crack": ["crack", "crack", "crack", "Crack", "cracks", "тріщина", "crack "],
    "inclusion": ["inclusion", "inclusion", "inclusion", "Inclusion", "incl", "включення"],
    "pitting": ["pitting", "pitting", "pitting", "Pitting", "pits", "pitted", "пітинг"],
    "patches": ["patches", "patches", "patches", "Patch", "patches ", "плями", "Patches"],
}
ANNOTATORS = {"A1": 0.015, "A2": 0.015, "A3": 0.11, "A4": 0.015}     # імовірність помилки
CAMERAS = {"cam1": 0.45, "cam2": 0.40, "cam3": 0.15}


def png_bytes(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/SynthSteel-6-raw")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--scale", type=float, default=1.0, help="множник кількості зображень")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(os.path.join(a.out, "_truth"), exist_ok=True)

    # 1. чисті кадри
    items = []
    children = np.random.SeedSequence(a.seed).spawn(len(CLASSES))
    for label, cls in enumerate(CLASSES):
        r = np.random.default_rng(children[label])
        for _ in range(int(COUNTS[cls] * a.scale)):
            img, meta = make_sample(label, r)
            items.append({"true_class": cls, "img": img, "severity": meta["severity"]})
        print(f"  {cls:10s} {int(COUNTS[cls] * a.scale)}  ({time.time() - t0:.0f} c)", flush=True)
    order = rng.permutation(len(items))
    items = [items[i] for i in order]

    # 2. камери, час, оператори
    cams = rng.choice(list(CAMERAS), len(items), p=list(CAMERAS.values()))
    start = np.datetime64("2026-09-01T06:00:00")
    secs = np.sort(rng.integers(0, 60 * 24 * 3600, len(items)))
    annot = rng.choice(list(ANNOTATORS), len(items), p=[0.3, 0.3, 0.2, 0.2])
    rows, truth = [], []
    for i, it in enumerate(items):
        it["camera"] = cams[i]
        it["annotator"] = annot[i]
        it["ts"] = start + np.timedelta64(int(secs[i]), "s")
        it["issues"] = []
        img = it["img"].astype(np.float64)
        if it["camera"] == "cam3":                         # дрейф камери: темніше + розфокус
            img = ndi.gaussian_filter(img, 0.8) * 0.72 - 6
            it["issues"].append("camera_drift")
        it["img"] = np.clip(np.round(img), 0, 255).astype(np.uint8)
        # шум у мітках
        lab = it["true_class"]
        if rng.random() < ANNOTATORS[it["annotator"]]:
            lab = rng.choice(CONFUSABLE[lab]) if rng.random() < 0.8 else rng.choice([c for c in CLASSES if c != lab])
            it["issues"].append("label_noise")
        it["label_clean_name"] = lab
        it["file"] = f"{it['camera']}_{str(it['ts']).replace('-', '').replace(':', '').replace('T', '_')}_{i:05d}.png"

    # 3. проблеми з файлами
    n = len(items)
    idx = rng.permutation(n)
    p = 0

    def take(k):
        nonlocal p
        s = idx[p:p + k]
        p += k
        return s

    files = []           # (file, bytes, item_index)
    special = {}
    for i in take(int(0.006 * n)):                          # порожні кадри
        kind = rng.choice(["black", "white", "gray"])
        v = {"black": 0, "white": 255, "gray": int(rng.integers(90, 160))}[kind]
        items[i]["img"] = np.clip(v + rng.integers(-1, 2, (64, 64)), 0, 255).astype(np.uint8)
        items[i]["issues"].append(f"blank_{kind}")
    for i in take(int(0.02 * n)):                           # інший розмір
        if rng.random() < 0.7:
            items[i]["img"] = np.array(Image.fromarray(items[i]["img"]).resize((128, 128), Image.BICUBIC))
            items[i]["issues"].append("size_128")
        else:
            pad = np.pad(items[i]["img"], ((8, 8), (0, 0)), mode="reflect")
            items[i]["img"] = pad
            items[i]["issues"].append("size_64x80")
    for i in take(int(0.01 * n)):                           # RGB
        g = items[i]["img"]
        items[i]["img"] = np.stack([g, g, np.clip(g.astype(int) + 3, 0, 255).astype(np.uint8)], -1)
        items[i]["issues"].append("rgb")
    corrupt = set(take(int(0.004 * n)).tolist())
    for i in corrupt:
        items[i]["issues"].append("corrupted")

    for i, it in enumerate(items):
        b = png_bytes(it["img"])
        if i in corrupt:
            b = b[: len(b) // 3]
        files.append((it["file"], b, i))

    # точні дублікати (у т.ч. з конфліктною міткою) та майже-дублікати
    dup_rows = []
    for k, i in enumerate(rng.choice(n, int(0.015 * n), replace=False)):
        if i in corrupt:
            continue
        it = items[i]
        f = it["file"].replace(".png", f"_copy{k}.png")
        files.append((f, png_bytes(it["img"]), i))
        lab = it["label_clean_name"]
        conflict = rng.random() < 0.25
        if conflict:
            lab = rng.choice([c for c in CLASSES if c != lab])
        dup_rows.append((f, i, lab, "exact_duplicate" + ("_conflict" if conflict else "")))
    for k, i in enumerate(rng.choice(n, int(0.01 * n), replace=False)):
        it = items[i]
        if i in corrupt or it["img"].ndim != 2 or it["img"].shape != (64, 64):
            continue
        img = np.roll(it["img"].astype(int), int(rng.choice([-1, 1])), axis=int(rng.integers(2)))
        img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
        f = it["file"].replace(".png", f"_re{k}.png")
        files.append((f, png_bytes(img), i))
        dup_rows.append((f, i, it["label_clean_name"], "near_duplicate"))

    # 4. таблиця розмітки
    def messy_date(ts):
        r = rng.random()
        s = str(ts)
        if r < 0.70:
            return s.replace("T", " ")
        if r < 0.88:
            d = pd.Timestamp(ts)
            return d.strftime("%d.%m.%Y %H:%M")
        if r < 0.97:
            return str(int(pd.Timestamp(ts).timestamp()))
        return ""

    def messy_speed():
        v = rng.normal(1.8, 0.25)
        r = rng.random()
        if r < 0.03:
            return ""
        if r < 0.04:
            return str(rng.choice([999, -1, 0, 85.0]))
        if r < 0.20:
            return f"{v:.2f}".replace(".", ",")
        return f"{v:.2f}"

    def spelled(c):
        return str(rng.choice(SPELLINGS[c]))

    annotations = []
    missing_label = set(rng.choice(n, int(0.015 * n), replace=False).tolist())
    unknown_label = set(rng.choice(n, int(0.005 * n), replace=False).tolist())
    no_row = set(rng.choice(n, int(0.004 * n), replace=False).tolist())
    for i, it in enumerate(items):
        if i in no_row:
            it["issues"].append("no_annotation_row")
            continue
        lab = spelled(it["label_clean_name"])
        if i in missing_label:
            lab = ""
            it["issues"].append("missing_label")
        elif i in unknown_label:
            lab = str(rng.choice(["???", "defect", "unknown", "?"]))
            it["issues"].append("unknown_label")
        annotations.append({"image_file": it["file"], "defect_class": lab, "annotator": it["annotator"],
                            "camera_id": it["camera"], "captured_at": messy_date(it["ts"]),
                            "line_speed_mps": messy_speed()})
    for f, i, lab, kind in dup_rows:
        it = items[i]
        annotations.append({"image_file": f, "defect_class": spelled(lab), "annotator": it["annotator"],
                            "camera_id": it["camera"], "captured_at": messy_date(it["ts"]),
                            "line_speed_mps": messy_speed()})
    for k in range(int(0.003 * n)):                         # рядки без файлу
        annotations.append({"image_file": f"cam{rng.integers(1, 4)}_lost_{k:04d}.png",
                            "defect_class": spelled(str(rng.choice(CLASSES))), "annotator": str(rng.choice(list(ANNOTATORS))),
                            "camera_id": f"cam{rng.integers(1, 4)}", "captured_at": "", "line_speed_mps": messy_speed()})
    ann = pd.DataFrame(annotations).sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    ann.to_csv(os.path.join(a.out, "annotations.csv"), index=False, encoding="utf-8")

    for f, b, _ in files:
        with open(os.path.join(img_dir, f), "wb") as fh:
            fh.write(b)

    # 5. «справжня» відповідь
    tr = []
    for f, b, i in files:
        it = items[i]
        iss = list(it["issues"])
        for df_, di, dl, kind in dup_rows:
            if df_ == f:
                iss = [x for x in iss if x not in ("no_annotation_row",)] + [kind]
        tr.append({"image_file": f, "source_index": int(i), "true_class": it["true_class"],
                   "annotated_class": it["label_clean_name"], "camera": it["camera"], "annotator": it["annotator"],
                   "severity": it["severity"], "issues": ";".join(iss)})
    pd.DataFrame(tr).to_csv(os.path.join(a.out, "_truth", "ground_truth.csv"), index=False, encoding="utf-8")

    summary = {"files": len(files), "annotation_rows": len(ann), "true_class_counts":
               pd.Series([it["true_class"] for it in items]).value_counts().to_dict(),
               "issues": pd.Series([x for it in tr for x in it["issues"].split(";") if x]).value_counts().to_dict(),
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "_truth", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
