"""
Крок 4. Очистка даних (ETL): data/raw/SynthSteel-6-raw -> data/SynthSteel-6.

Щоб уникнути витоку даних між вибірками, спочатку розбиваємо дані, а вже потім очищуємо:
   1. видалити рядки без файлу, файли без розмітки, пошкоджені файли, порожні/невизначені мітки, порожні кадри;
   2. привести всі кадри до 64x64 у відтінках сірого;
   3. знайти групи копій (точні та майже-копії) і розбити на train/val/test 70/15/15 ЦІЛИМИ ГРУПАМИ;
   4. train: видалити групи копій з різними мітками, залишити по одному кадру з групи;
      val/test: мітки замінити еталонними (_truth, «перевірка експертом»), залишити по одному кадру з групи;
   5. параметри калібрування cam3 оцінити лише на train і застосувати до всіх вибірок;
   6. фільтр підозрілих міток навчати і застосовувати лише в межах train (out-of-fold);
   7. почистити метадані, записати NPZ і metadata.csv та перевірити, що їх ID збігаються;
   8. окремо записати «брудний» варіант (без очистки) для перевірки ефекту очистки;
   9. підготувати нову відкладену вибірку з data/raw/SynthSteel-6-holdout (якщо вона згенерована).

Запуск:  python 4_prepare_data.py
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.features import random_conv_features
from src.raw_data import CLASSES, inventory, near_duplicates

CLASSES_UA = {"normal": "без дефекту", "scratch": "подряпина", "crack": "тріщина",
              "inclusion": "неметалеве включення", "pitting": "точкова корозія (пітинг)",
              "patches": "плями / нерівномірність поверхні"}
SPLITS = ["train", "val", "test"]


class Funnel:
    def __init__(self, df):
        self.steps = [("Усього записів (файли ∪ розмітка)", len(df), 0, "")]
        self.removed = {}

    def drop(self, df, mask, step, reason):
        gone = df[mask]
        for f in gone.image_file:
            self.removed[f] = step
        df = df[~mask].copy()
        self.steps.append((step, len(df), int(mask.sum()), reason))
        print(f"  {step:50s} -{int(mask.sum()):5d}  -> {len(df)}", flush=True)
        return df

    def note(self, step, n_left, reason):
        self.steps.append((step, n_left, 0, reason))
        print(f"  {step:50s}   {'':5s}  -> {n_left}  ({reason})", flush=True)


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def drop_unusable(df, fn):
    df = fn.drop(df, ~df.has_file, "Рядок розмітки без файлу", "немає зображення")
    df = fn.drop(df, ~df.has_annotation, "Файл без рядка розмітки", "немає мітки")
    df = fn.drop(df, df.readable != True, "Пошкоджений файл", "PNG не відкривається")  # noqa: E712
    df = fn.drop(df, df.label.isna(), "Порожня / невизначена мітка", "'', '?', 'unknown', 'defect' ...")
    blank = (df["std"] < 3) | (df.frac_dark > 0.9) | (df.frac_bright > 0.9)
    return fn.drop(df, blank, "Порожній кадр", "std < 3 або >90 % пікселів чорні/пересвічені")


def duplicate_groups(df, images):
    """Групи копій: точні (однаковий md5) та майже-копії об'єднуються в одну групу (union-find)."""
    uf = UnionFind()
    for f in df.image_file:
        uf.find(f)
    for _, g in df.groupby("md5"):
        fs = g.image_file.tolist()
        for f in fs[1:]:
            uf.union(fs[0], f)
    uniq = df.drop_duplicates("md5").image_file.tolist()
    pairs, _ = near_duplicates(uniq, images)
    for f1, f2, _, _ in pairs:
        uf.union(f1, f2)
    return df.image_file.map(uf.find), pairs


def group_split(df, fractions, seed):
    """Стратифіковане розбиття ЦІЛИМИ групами копій (страти - мітка й камера першого кадру групи)."""
    rng = np.random.default_rng(seed)
    groups = df.sort_values("image_file").groupby("dup_group").agg(label=("label", "first"),
                                                                   camera=("camera_from_name", "first"))
    split = pd.Series("train", index=groups.index)
    for _, g in groups.groupby(["label", "camera"]):
        idx = rng.permutation(g.index.to_numpy())
        n_te = int(round(len(idx) * fractions[2]))
        n_va = int(round(len(idx) * fractions[1]))
        split[idx[:n_te]] = "test"
        split[idx[n_te:n_te + n_va]] = "val"
    return df.dup_group.map(split)


def calibrate(images, files, gain, offset):
    for f in files:
        images[f] = np.clip(np.round(images[f].astype(np.float64) * gain + offset), 0, 255).astype(np.uint8)


def read_truth(raw_dir):
    path = os.path.join(raw_dir, "_truth", "ground_truth.csv")
    if not os.path.exists(path):
        return None
    gt = pd.read_csv(path, keep_default_na=False)
    gt["issues"] = gt.issues.fillna("")
    return gt.set_index("image_file")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/SynthSteel-6-raw")
    ap.add_argument("--holdout-raw", default="data/raw/SynthSteel-6-holdout")
    ap.add_argument("--out", default="data/SynthSteel-6")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--noise-threshold", type=float, default=0.02)
    ap.add_argument("--search-frac", default="0.35,0.35", help="частка train,val у підмножині для пошуку")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    truth = read_truth(a.raw)
    if truth is None:
        raise SystemExit("Немає _truth/ground_truth.csv: еталонні мітки val/test взяти нізвідки.")

    print("1. Інвентаризація і відсіювання ...", flush=True)
    df, images = inventory(a.raw, verbose=False)
    fn = Funnel(df)
    df = drop_unusable(df, fn)
    nonstd = ~((df["mode"] == "L") & (df.width == 64) & (df.height == 64))
    n_format_fixed = int(nonstd.sum())
    fn.note("Приведено до L 64×64", len(df), f"перетворено {n_format_fixed} файлів (RGB / 128×128 / 64×80)")
    raw_images = {f: images[f].copy() for f in df.image_file}      # некалібровані копії для «брудного» варіанту

    print("2. Групи копій і розбиття ...", flush=True)
    df["dup_group"], pairs = duplicate_groups(df, images)
    fr = (0.70, 0.15, 0.15)
    df["split"] = group_split(df, fr, a.seed)
    fn.note("Розбиття групами копій 70/15/15", len(df),
            ", ".join(f"{k}: {v}" for k, v in df.split.value_counts().items()) + f"; {len(pairs)} пар майже-копій")
    dirty_train = df[df.split == "train"].copy()                   # train до очистки (для перевірки ефекту)
    src = truth.loc[df.image_file, "source_index"].to_numpy()
    leaks = int((pd.Series(df.split.to_numpy()).groupby(src).nunique() > 1).sum())

    print("3. Мітки і копії в межах кожної вибірки ...", flush=True)
    df["annotated_label"] = df.label
    ev = df.split != "train"
    df.loc[ev, "label"] = truth.loc[df.loc[ev, "image_file"], "true_class"].to_numpy()
    n_relabeled = {s: int((df[df.split == s].label != df[df.split == s].annotated_label).sum()) for s in SPLITS}
    fn.note("Еталонні мітки для val/test", len(df), f"виправлено міток: val {n_relabeled['val']}, "
                                                    f"test {n_relabeled['test']} (за _truth)")
    conflict = (df.groupby("dup_group").label.transform("nunique") > 1) & (df.split == "train")
    df = fn.drop(df, conflict, "train: група копій з різними мітками", "мітка неоднозначна - видалити всю групу")
    keep = df.sort_values("image_file").drop_duplicates("dup_group").image_file
    df = fn.drop(df, ~df.image_file.isin(keep), "Зайва копія (точна або майже)", "у кожній групі залишено один кадр")

    print("4. Калібрування cam3 (параметри лише з train) ...", flush=True)
    tr = df[df.split == "train"]
    ref = tr[tr.camera_from_name.isin(["cam1", "cam2"])]
    c3 = tr[tr.camera_from_name == "cam3"]
    gain = float(ref["std"].median() / c3["std"].median())
    offset = float(ref["mean"].median() - c3["mean"].median() * gain)
    calibrate(images, df[df.camera_from_name == "cam3"].image_file, gain, offset)
    df["calibrated"] = df.camera_from_name == "cam3"
    fn.note("Калібрування cam3", len(df), f"x' = {gain:.3f}·x {offset:+.1f}, оцінено на {len(c3)} кадрах train, "
                                          f"застосовано до {int(df.calibrated.sum())} кадрів")

    print("5. Підозрілі мітки в train (out-of-fold) ...", flush=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    df = df.reset_index(drop=True)
    df["p_given_label"] = np.nan
    tr_idx = df.index[df.split == "train"]
    F = random_conv_features(np.stack([images[f] for f in df.loc[tr_idx, "image_file"]]))
    y = df.loc[tr_idx, "label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced"))
    P = cross_val_predict(clf, F, y, cv=StratifiedKFold(5, shuffle=True, random_state=a.seed), method="predict_proba")
    df.loc[tr_idx, "p_given_label"] = P[np.arange(len(y)), y]
    suspicious = df.p_given_label < a.noise_threshold
    df = fn.drop(df, suspicious, "train: підозріла мітка", f"out-of-fold p(мітка) < {a.noise_threshold}, "
                                                           "модель навчена лише на train")

    print("6. Метадані ...", flush=True)
    sp = df.line_speed.where((df.line_speed >= 0.5) & (df.line_speed <= 4.0))
    meta_fix = {"line_speed_to_null": int(df.line_speed.notna().sum() - sp.notna().sum()),
                "comma_decimal_fixed": int(df.line_speed_mps.fillna("").str.contains(",").sum()),
                "dates_parsed": int(df.captured_at_parsed.notna().sum()),
                "dates_missing": int(df.captured_at_parsed.isna().sum())}
    fn.note("Очищення метаданих", len(df), json.dumps(meta_fix, ensure_ascii=False))

    # ----------------------------------------------------------------- запис
    label_id = {c: i for i, c in enumerate(CLASSES)}
    df["label_id"] = df.label.map(label_id).astype(int)
    srng = np.random.default_rng(a.seed + 1)
    ftr, fva = [float(v) for v in a.search_frac.split(",")]
    df["in_search_subset"] = False
    for (sp_, _), g in df[df.split.isin(["train", "val"])].groupby(["split", "label"]):
        k = max(5, int(round(len(g) * (ftr if sp_ == "train" else fva))))
        df.loc[srng.choice(g.index, min(k, len(g)), replace=False), "in_search_subset"] = True
    df = df.sort_values(["split", "image_file"]).reset_index(drop=True)
    df["id"] = np.arange(len(df))
    X = np.stack([images[f] for f in df.image_file])
    yv = df.label_id.to_numpy().astype(np.int64)
    arrays = {}
    for s in SPLITS:
        m = (df.split == s).to_numpy()
        arrays[f"x_{s}"], arrays[f"y_{s}"], arrays[f"id_{s}"] = X[m], yv[m], df.id.to_numpy()[m]
    for s in ["train", "val"]:
        m = ((df.split == s) & df.in_search_subset).to_numpy()
        arrays[f"x_search_{s}"], arrays[f"y_search_{s}"], arrays[f"id_search_{s}"] = X[m], yv[m], df.id.to_numpy()[m]
    np.savez_compressed(os.path.join(a.out, "synthsteel6_64.npz"), **arrays)

    meta = pd.DataFrame({
        "id": df.id, "source_file": df.image_file, "split": df.split, "label": df.label_id, "class_name": df.label,
        "class_name_ua": df.label.map(CLASSES_UA), "annotated_class": df.annotated_label,
        "camera_id": df.camera_from_name, "annotator": df.annotator,
        "captured_at": df.captured_at_parsed.dt.strftime("%Y-%m-%d %H:%M:%S"), "line_speed_mps": sp.round(3),
        "calibrated": df.calibrated, "format_fixed": ~((df["mode"] == "L") & (df.width == 64) & (df.height == 64)),
        "orig_mode": df["mode"], "orig_w": df.width.astype(int), "orig_h": df.height.astype(int),
        "p_given_label": df.p_given_label.round(4), "in_search_subset": df.in_search_subset})
    meta.to_csv(os.path.join(a.out, "metadata.csv"), index=False, encoding="utf-8")

    # перевірка: metadata.csv і NPZ описують ті самі кадри в тому самому порядку
    meta_back = pd.read_csv(os.path.join(a.out, "metadata.csv"))
    with np.load(os.path.join(a.out, "synthsteel6_64.npz")) as z:
        for s in SPLITS:
            ms = meta_back[meta_back.split == s]
            assert np.array_equal(z[f"id_{s}"], ms.id.to_numpy()), f"ID {s} не збігаються"
            assert np.array_equal(z[f"y_{s}"], ms.label.to_numpy()), f"мітки {s} не збігаються"
        for s in ["train", "val"]:
            ms = meta_back[(meta_back.split == s) & meta_back.in_search_subset]
            assert np.array_equal(z[f"id_search_{s}"], ms.id.to_numpy()), f"ID search_{s} не збігаються"
    print("  metadata.csv і NPZ: ID і мітки збігаються", flush=True)

    # «брудний» варіант для перевірки ефекту очистки: train без очистки (копії, шум у мітках, без калібрування),
    # val/test - ті самі кадри, що й у чистому варіанті, але без калібрування; мітки val/test - еталонні
    dirty = {"x_train": np.stack([raw_images[f] for f in dirty_train.image_file]),
             "y_train": dirty_train.label.map(label_id).to_numpy().astype(np.int64)}
    for s in ["val", "test"]:
        m = df.split == s
        dirty[f"x_{s}"] = np.stack([raw_images[f] for f in df[m].image_file])
        dirty[f"y_{s}"], dirty[f"id_{s}"] = arrays[f"y_{s}"], arrays[f"id_{s}"]
    np.savez_compressed(os.path.join(a.out, "dirty_64.npz"), **dirty)

    tr = df.split == "train"
    counts = df[tr].label.value_counts().reindex(CLASSES)
    w = (len(df[tr]) / (len(CLASSES) * counts)).round(4)
    xtr = arrays["x_train"].astype(np.float64) / 255.0
    info = {"name": "SynthSteel-6", "version": "3.0 (розбиття до очистки, еталонні мітки val/test)", "seed": a.seed,
            "image_size": [64, 64], "channels": 1, "dtype": "uint8", "classes": CLASSES, "classes_ua": CLASSES_UA,
            "total": int(len(df)), "split_counts": {k: int(v) for k, v in df.split.value_counts().items()},
            "class_counts": {s: df[df.split == s].label.value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()
                             for s in SPLITS},
            "class_weights": w.to_dict(),
            "search_subset_counts": {k: int(v) for k, v in df[df.in_search_subset].split.value_counts().items()},
            "train_mean": round(float(xtr.mean()), 6), "train_std": round(float(xtr.std()), 6),
            "camera_calibration": {"camera": "cam3", "gain": round(gain, 4), "offset": round(offset, 2),
                                   "fitted_on": "train"},
            "eval_labels": "val/test: еталонні мітки з _truth", "dirty_train_size": int(len(dirty_train)),
            "generator": "1_generate_raw_data.py -> 4_prepare_data.py"}

    # ---------------------------------------------------- нова відкладена вибірка
    holdout = None
    if os.path.exists(os.path.join(a.holdout_raw, "annotations.csv")):
        print("7. Відкладена вибірка ...", flush=True)
        holdout = prepare_holdout(a.holdout_raw, a.out, gain, offset, set(df.md5), label_id)
        info["holdout"] = holdout
    else:
        print(f"  ({a.holdout_raw} не знайдено - відкладену вибірку пропущено; "
              f"згенеруй її: python 1_generate_raw_data.py --out {a.holdout_raw} --seed 7 --scale 0.5)")
    with open(os.path.join(a.out, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # ---------------------------------------------------- оцінка якості очистки (синтетика)
    gt = truth.reset_index()
    kept = set(df.image_file)
    rows = []
    for k in sorted({x for s in gt.issues for x in s.split(";") if x}):
        sub = gt[gt.issues.str.split(";").map(lambda l: k in l)]
        removed = int((~sub.image_file.isin(kept)).sum())
        rows.append({"issue": k, "n": len(sub), "removed": removed, "kept": len(sub) - removed})
    clean_items = gt[gt.issues == ""]
    kept_df = df.set_index("image_file")
    wrong = kept_df.label != truth.loc[kept_df.index, "true_class"]
    quality = {"by_issue": rows, "clean_items": len(clean_items),
               "clean_removed": int((~clean_items.image_file.isin(kept)).sum()),
               "final_label_noise": int(wrong.sum()), "final_label_noise_rate": round(float(wrong.mean()), 4),
               "final_label_noise_by_split": {s: int(wrong[kept_df.split == s].sum()) for s in SPLITS},
               "raw_label_noise_rate": round(float((gt.annotated_class != gt.true_class).mean()), 4),
               "sources_in_several_splits": leaks,
               "relabeled_val_test": n_relabeled}

    log = {"funnel": [{"step": s, "remaining": r, "removed": d, "comment": c} for s, r, d, c in fn.steps],
           "format_fixed": n_format_fixed, "near_duplicate_pairs": len(pairs), "metadata": meta_fix,
           "quality_vs_truth": quality, "holdout": holdout, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "cleaning_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2, default=str)
    write_report(log, info, a.out)
    old = os.path.join(a.out, "review_queue.csv")
    if os.path.exists(old):
        os.remove(old)      # більше не потрібна: мітки val/test тепер еталонні
    print(f"Чистий датасет: {len(df)} зображень -> {a.out} ({time.time() - t0:.0f} c)")


def prepare_holdout(raw_dir, out, gain, offset, main_md5, label_id):
    """Нова відкладена вибірка (інший seed генератора): лише відсіювання, без копій, калібрування з train,
    еталонні мітки. Використовується один раз - для фінальних метрик уже вибраних моделей."""
    truth = read_truth(raw_dir)
    df, images = inventory(raw_dir, verbose=False)
    n0 = len(df)
    df = df[df.has_file & (df.readable == True)]  # noqa: E712
    blank = (df["std"] < 3) | (df.frac_dark > 0.9) | (df.frac_bright > 0.9)
    df = df[~blank].copy()
    df["dup_group"], _ = duplicate_groups(df, images)
    df = df.sort_values("image_file").drop_duplicates("dup_group")
    overlap = int(df.md5.isin(main_md5).sum())
    df = df[~df.md5.isin(main_md5)]
    calibrate(images, df[df.camera_from_name == "cam3"].image_file, gain, offset)
    df["label"] = truth.loc[df.image_file, "true_class"].to_numpy()
    df = df.sort_values("image_file").reset_index(drop=True)
    x = np.stack([images[f] for f in df.image_file])
    y = df.label.map(label_id).to_numpy().astype(np.int64)
    ids = np.arange(len(df)) + 1_000_000
    np.savez_compressed(os.path.join(out, "holdout_64.npz"), x_holdout=x, y_holdout=y, id_holdout=ids)
    pd.DataFrame({"id": ids, "source_file": df.image_file, "label": y, "class_name": df.label,
                  "camera_id": df.camera_from_name}).to_csv(os.path.join(out, "metadata_holdout.csv"), index=False,
                                                            encoding="utf-8")
    counts = df.label.value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()
    print(f"  відкладена вибірка: {len(df)} кадрів з {n0}, збігів з основними даними: {overlap}", flush=True)
    return {"total": int(len(df)), "raw_records": int(n0), "md5_overlap_with_main": overlap, "class_counts": counts,
            "source": raw_dir}


def write_report(log, info, out):
    L = ["# Звіт про очистку даних (ETL): SynthSteel-6-raw → SynthSteel-6\n",
         "Розбиття на вибірки виконано до очистки, цілими групами копій. Калібрування cam3 і фільтр міток "
         "навчаються лише на train. Мітки val/test - еталонні (`_truth`).\n",
         "## Воронка очистки\n", "| Крок | Видалено | Залишилось | Коментар |", "|---|---|---|---|"]
    for s in log["funnel"]:
        L.append(f"| {s['step']} | {s['removed'] or ''} | {s['remaining']} | {s['comment']} |")
    L += ["", "## Результат\n", "| Вибірка | " + " | ".join(info["classes"]) + " | Усього |",
          "|---" * (len(info["classes"]) + 2) + "|"]
    for s in SPLITS:
        c = info["class_counts"][s]
        L.append(f"| {s} | " + " | ".join(str(c[k]) for k in info["classes"]) + f" | {sum(c.values())} |")
    if info.get("holdout"):
        c = info["holdout"]["class_counts"]
        L.append("| відкладена (holdout) | " + " | ".join(str(c[k]) for k in info["classes"]) +
                 f" | {sum(c.values())} |")
    L += ["", f"Калібрування cam3 (оцінено на train): x' = {info['camera_calibration']['gain']}·x "
              f"{info['camera_calibration']['offset']:+}.", ""]
    q = log["quality_vs_truth"]
    L += ["## Наскільки добре очистка знайшла проблеми (перевірка за `_truth/`)\n",
          "| Внесена проблема | Кадрів | Видалено | Залишено |", "|---|---|---|---|"]
    for r in q["by_issue"]:
        L.append(f"| {r['issue']} | {r['n']} | {r['removed']} | {r['kept']} |")
    L += ["",
          f"- Кадрів без жодної проблеми: {q['clean_items']}, з них видалено: **{q['clean_removed']}**.",
          f"- Шум у мітках: у сирих даних **{q['raw_label_noise_rate']:.1%}**, у чистому датасеті "
          f"**{q['final_label_noise_rate']:.1%}** (за вибірками: {q['final_label_noise_by_split']}).",
          f"- Еталонними мітками виправлено: {q['relabeled_val_test']}.",
          f"- Джерельних кадрів, копії яких потрапили в різні вибірки: **{q['sources_in_several_splits']}**.", ""]
    with open(os.path.join(out, "CLEANING_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
