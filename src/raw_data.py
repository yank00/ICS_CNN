"""Читання сирих даних: інвентаризація файлів, нормалізація міток, розбір дат і чисел, пошук дублікатів."""

import hashlib
import os
import re

import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["normal", "scratch", "crack", "inclusion", "pitting", "patches"]

# словник нормалізації міток (усі відомі варіанти написання -> канонічний клас)
LABEL_MAP = {
    "normal": "normal", "ok": "normal", "nodefect": "normal", "no_defect": "normal", "бездефекту": "normal",
    "scratch": "scratch", "scratches": "scratch", "подряпина": "scratch",
    "crack": "crack", "cracks": "crack", "тріщина": "crack",
    "inclusion": "inclusion", "incl": "inclusion", "включення": "inclusion",
    "pitting": "pitting", "pits": "pitting", "pitted": "pitting", "пітинг": "pitting",
    "patches": "patches", "patch": "patches", "плями": "patches",
}


def normalize_label(s):
    """'  Scratch ' -> 'scratch'; 'OK' -> 'normal'; '???' / '' -> None."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    k = re.sub(r"[\s\-]+", "", str(s).strip().lower())
    k = k.replace("no_defect", "nodefect")
    return LABEL_MAP.get(k, LABEL_MAP.get(k.replace("_", ""), None))


def parse_datetime(s):
    """Розбір дати в одному з трьох форматів: ISO, 'дд.мм.рррр гг:хх', unix-час."""
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() == "":
        return pd.NaT
    s = str(s).strip()
    if re.fullmatch(r"\d{9,11}", s):
        return pd.to_datetime(int(s), unit="s")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            pass
    return pd.NaT


def parse_speed(s):
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() == "":
        return np.nan
    try:
        return float(str(s).replace(",", "."))
    except ValueError:
        return np.nan


def read_image(path):
    """Повертає (масив або None, інформація про файл)."""
    info = {"readable": False, "mode": None, "width": None, "height": None, "error": None,
            "file_bytes": os.path.getsize(path)}
    try:
        with Image.open(path) as im:
            im.load()
            info.update(mode=im.mode, width=im.width, height=im.height, readable=True)
            arr = np.asarray(im)
        return arr, info
    except Exception as e:                       # noqa: BLE001
        info["error"] = type(e).__name__ + ": " + str(e)[:80]
        return None, info


def to_gray64(arr: np.ndarray) -> np.ndarray:
    """Приведення до 64×64 у відтінках сірого: RGB -> L, центральний квадрат, зміна розміру."""
    im = Image.fromarray(arr)
    if im.mode != "L":
        im = im.convert("L")
    w, h = im.size
    if w != h:
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if im.size != (64, 64):
        im = im.resize((64, 64), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def inventory(raw_dir: str, verbose=True) -> tuple[pd.DataFrame, dict]:
    """
    Повна інвентаризація сирого датасету: кожен файл + рядок розмітки (outer join).
    Повертає (DataFrame, словник зображень 64×64 за назвою файлу).
    """
    img_dir = os.path.join(raw_dir, "images")
    ann = pd.read_csv(os.path.join(raw_dir, "annotations.csv"), dtype=str, keep_default_na=False)
    ann["has_annotation"] = True
    files = sorted(f for f in os.listdir(img_dir) if not f.startswith("."))
    recs, images = [], {}
    for k, f in enumerate(files):
        arr, info = read_image(os.path.join(img_dir, f))
        r = {"image_file": f, "has_file": True, **info}
        if arr is not None:
            g = to_gray64(arr)
            images[f] = g
            x = g.astype(np.float64)
            r.update(mean=x.mean(), std=x.std(), p01=np.percentile(x, 1), p99=np.percentile(x, 99),
                     frac_dark=(g <= 5).mean(), frac_bright=(g >= 250).mean(),
                     md5=hashlib.md5(g.tobytes()).hexdigest())
        recs.append(r)
        if verbose and (k + 1) % 2000 == 0:
            print(f"  прочитано {k + 1}/{len(files)}", flush=True)
    inv = pd.DataFrame(recs)
    df = inv.merge(ann, on="image_file", how="outer")
    df["has_file"] = df["has_file"].fillna(False).astype(bool)
    df["has_annotation"] = df["has_annotation"].fillna(False).astype(bool)
    df["label"] = df["defect_class"].map(normalize_label)
    df["captured_at_parsed"] = df["captured_at"].map(parse_datetime)
    df["line_speed"] = df["line_speed_mps"].map(parse_speed)
    df["camera_from_name"] = df["image_file"].str.extract(r"^(cam\d)_")[0]
    return df, images


def detail_signature(gray64: np.ndarray) -> np.ndarray:
    """Нормований вектор 16×16 з високочастотної складової (без освітлення) для пошуку майже-копій."""
    from scipy import ndimage as ndi
    x = gray64.astype(np.float32)
    hp = x - ndi.gaussian_filter(x, 3)
    v = hp.reshape(16, 4, 16, 4).mean((1, 3)).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def shifted_mad(a: np.ndarray, b: np.ndarray, max_shift=1) -> float:
    """Мінімальна середня абсолютна різниця пікселів з урахуванням зсуву до max_shift."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    best = np.inf
    m = max_shift
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            sa = a[m + dy:64 - m + dy, m + dx:64 - m + dx]
            sb = b[m:64 - m, m:64 - m]
            best = min(best, float(np.abs(sa - sb).mean()))
    return best


def near_duplicates(files, images, sim_threshold=0.6, mad_threshold=4.0):
    """
    Пари майже-копій: кандидати за косинусною подібністю підписів деталізації,
    підтвердження - попіксельна різниця з урахуванням зсуву на 1 піксель.
    Повертає (список (f1, f2, sim, mad), масив макс. подібності до сусіда).
    """
    sig = np.stack([detail_signature(images[f]) for f in files]).astype(np.float32)
    nn = np.zeros(len(files), np.float32)
    pairs = []
    for i in range(0, len(files), 1000):
        S = sig[i:i + 1000] @ sig.T
        for r in range(S.shape[0]):
            S[r, i + r] = -1
        nn[i:i + S.shape[0]] = S.max(1)
        rr, cc = np.where(S > sim_threshold)
        for r, c in zip(rr, cc):
            a, b = i + r, c
            if a < b:
                mad = shifted_mad(images[files[a]], images[files[b]])
                if mad <= mad_threshold:
                    pairs.append((files[a], files[b], float(S[r, c]), mad))
    return pairs, nn
