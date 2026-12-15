"""
Крок 2. Підготовка реального датасету NEU-CLS (Northeastern University) у тому ж форматі, що й SynthSteel-6:
зображення 64x64 у відтінках сірого, розбиття train/val/test 60/20/20, видалення дублікатів.

Архів: https://figshare.com/articles/dataset/NEU-CLS/28903550
Запуск:  python 2_convert_neu.py --src NEU-CLS.zip
"""
import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
CLASSES_UA = {
    "crazing": "сітка тріщин",
    "inclusion": "неметалеве включення",
    "patches": "плями",
    "pitted_surface": "точкова корозія (пітинг)",
    "rolled_in_scale": "вкатана окалина",
    "scratches": "подряпини",
}
# відповідність класам SynthSteel-6 (для аналізу перенесення)
SYNTH_ANALOG = {"crazing": "crack", "inclusion": "inclusion", "patches": "patches",
                "pitted_surface": "pitting", "rolled_in_scale": None, "scratches": "scratch"}

ALIASES = {
    "cr": "crazing", "crazing": "crazing",
    "in": "inclusion", "inclusion": "inclusion",
    "pa": "patches", "patch": "patches", "patches": "patches",
    "ps": "pitted_surface", "pittedsurface": "pitted_surface", "pitted": "pitted_surface",
    "rs": "rolled_in_scale", "rolledinscale": "rolled_in_scale", "rolled": "rolled_in_scale",
    "sc": "scratches", "scratch": "scratches", "scratches": "scratches",
}
EXT = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def detect_class(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"([A-Za-z]+)", stem)           # префікс файлу: Cr_1, PS12, crazing_5
    if m and norm(m.group(1)) in ALIASES:
        return ALIASES[norm(m.group(1))]
    for part in reversed(os.path.normpath(path).split(os.sep)[:-1]):  # назви папок
        if norm(part) in ALIASES:
            return ALIASES[norm(part)]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/NEU-CLS-64")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--split", default="0.6,0.2,0.2")
    a = ap.parse_args()

    src = a.src
    tmp = None
    if src.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp()
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        src = tmp

    files = []
    for dp, _, fns in os.walk(src):
        if "__MACOSX" in dp:
            continue
        for fn in fns:
            if fn.lower().endswith(EXT) and not fn.startswith("."):
                files.append(os.path.join(dp, fn))
    files.sort()

    recs, unknown, seen = [], [], set()
    for f in files:
        c = detect_class(os.path.relpath(f, src))
        if c is None:
            unknown.append(os.path.relpath(f, src))
            continue
        im = Image.open(f).convert("L")
        orig = im.size
        arr = np.asarray(im.resize((a.size, a.size), Image.LANCZOS), dtype=np.uint8)
        h = hashlib.md5(np.asarray(im).tobytes()).hexdigest()
        if h in seen:          # деякі дзеркала містять копії одних і тих самих файлів
            continue
        seen.add(h)
        recs.append((c, os.path.relpath(f, src), orig, arr))

    if unknown:
        print(f"[!] не вдалося визначити клас для {len(unknown)} файлів, напр.: {unknown[:5]}")
    if not recs:
        raise SystemExit("Не знайдено жодного зображення NEU. Перевір архів.")

    rng = np.random.default_rng(a.seed)
    fr = [float(x) for x in a.split.split(",")]
    rows, X, y = [], [], []
    os.makedirs(a.out, exist_ok=True)
    for label, c in enumerate(CLASSES):
        items = [r for r in recs if r[0] == c]
        n = len(items)
        n_tr, n_va = int(round(n * fr[0])), int(round(n * fr[1]))
        order = rng.permutation(n)
        for rank, i in enumerate(order):
            _, rel, orig, arr = items[i]
            sp = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")
            fn = f"images/{sp}/{c}/{c}_{i:04d}.png"
            os.makedirs(os.path.join(a.out, os.path.dirname(fn)), exist_ok=True)
            Image.fromarray(arr).save(os.path.join(a.out, fn), optimize=True)
            rows.append(dict(id=len(rows), filename=fn, split=sp, label=label, class_name=c,
                             class_name_ua=CLASSES_UA[c], synth_analog=SYNTH_ANALOG[c],
                             source_file=rel, orig_w=orig[0], orig_h=orig[1]))
            X.append(arr)
            y.append(label)

    df = pd.DataFrame(rows)
    X, y = np.stack(X), np.array(y, dtype=np.int64)
    df.to_csv(os.path.join(a.out, "metadata.csv"), index=False, encoding="utf-8")
    arrays = {}
    for sp in ["train", "val", "test"]:
        mk = (df.split == sp).to_numpy()
        arrays[f"x_{sp}"], arrays[f"y_{sp}"], arrays[f"id_{sp}"] = X[mk], y[mk], df.id.to_numpy()[mk]
    np.savez_compressed(os.path.join(a.out, f"neucls_{a.size}.npz"), **arrays)

    tr = X[(df.split == "train").to_numpy()].astype(np.float64) / 255.0
    info = dict(name="NEU-CLS-64", source="NEU surface defect database (Song & Yan), NEU-CLS",
                role="external validation", seed=a.seed, image_size=[a.size, a.size], channels=1,
                classes=CLASSES, classes_ua=CLASSES_UA, synth_analog=SYNTH_ANALOG,
                total=int(len(df)), per_class={c: int((df.class_name == c).sum()) for c in CLASSES},
                split_counts={k: int(v) for k, v in df.split.value_counts().items()},
                skipped_unknown=len(unknown), duplicates_removed=len(files) - len(unknown) - len(recs),
                train_mean=round(float(tr.mean()), 6), train_std=round(float(tr.std()), 6))
    with open(os.path.join(a.out, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
