"""
Крок 4. Очистка даних (ETL): data/raw/SynthSteel-6-raw -> data/SynthSteel-6.

Кроки очистки (рішення прийняті за результатами EDA, див. 3_eda.ipynb):
   1. видалити рядки без файлу, файли без розмітки, пошкоджені файли;
   2. нормалізувати назви класів, видалити порожні/невизначені мітки;
   3. видалити порожні кадри (std < 3, чорні, пересвічені);
   4. привести всі кадри до 64x64 у відтінках сірого;
   5. відкалібрувати яскравість камери cam3;
   6. видалити дублікати і майже-дублікати (групи з різними мітками - повністю);
   7. стратифіковано розбити на train/val/test 70/15/15 (після видалення дублікатів!);
   8. видалити з train кадри з підозрілою міткою; у val/test - передати на перевірку (review_queue.csv);
   9. почистити метадані (дати, кома в числах, викиди).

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
        print(f"  {step:45s} -{int(mask.sum()):5d}  -> {len(df)}", flush=True)
        return df

    def note(self, step, n_left, reason):
        self.steps.append((step, n_left, 0, reason))
        print(f"  {step:45s}   {'':5s}  -> {n_left}  ({reason})", flush=True)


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


def stratified_split(df, fractions, seed, by):
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index)
    for _, g in df.groupby(by):
        idx = rng.permutation(g.index.to_numpy())
        n = len(idx)
        n_te = int(round(n * fractions[2]))
        n_va = int(round(n * fractions[1]))
        split[idx[:n_te]] = "test"
        split[idx[n_te:n_te + n_va]] = "val"
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/SynthSteel-6-raw")
    ap.add_argument("--out", default="data/SynthSteel-6")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--noise-threshold", type=float, default=0.02)
    ap.add_argument("--search-frac", default="0.35,0.35", help="частка train,val у підмножині для ICS")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)

    print("1. Інвентаризація ...", flush=True)
    df, images = inventory(a.raw, verbose=False)
    fn = Funnel(df)

    print("2-4. Відсіювання ...", flush=True)
    df = fn.drop(df, ~df.has_file, "Рядок розмітки без файлу", "немає зображення")
    df = fn.drop(df, ~df.has_annotation, "Файл без рядка розмітки", "немає мітки")
    df = fn.drop(df, df.readable != True, "Пошкоджений файл", "PNG не відкривається")  # noqa: E712
    df = fn.drop(df, df.label.isna(), "Порожня / невизначена мітка", "'', '?', 'unknown', 'defect' ...")
    blank = (df["std"] < 3) | (df.frac_dark > 0.9) | (df.frac_bright > 0.9)
    df = fn.drop(df, blank, "Порожній кадр", "std < 3 або >90 % пікселів чорні/пересвічені")

    print("5. Уніфікація формату ...", flush=True)
    nonstd = ~((df["mode"] == "L") & (df.width == 64) & (df.height == 64))
    fn.note("Приведено до L 64×64", len(df), f"перетворено {int(nonstd.sum())} файлів (RGB / 128×128 / 64×80)")
    n_format_fixed = int(nonstd.sum())

    print("6. Калібрування камери ...", flush=True)
    ref = df[df.camera_from_name.isin(["cam1", "cam2"])]
    c3 = df[df.camera_from_name == "cam3"]
    gain = float(ref["std"].median() / c3["std"].median())
    offset = float(ref["mean"].median() - c3["mean"].median() * gain)
    for f in c3.image_file:
        images[f] = np.clip(np.round(images[f].astype(np.float64) * gain + offset), 0, 255).astype(np.uint8)
    df["calibrated"] = df.camera_from_name == "cam3"
    fn.note("Калібрування cam3", len(df), f"x' = {gain:.3f}·x {offset:+.1f} для {len(c3)} кадрів")

    print("7-8. Дублікати ...", flush=True)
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
    df["dup_cluster"] = df.image_file.map(uf.find)
    csize = df.groupby("dup_cluster").image_file.transform("size")
    conflict = df.groupby("dup_cluster").label.transform("nunique") > 1
    n_exact = int(df.duplicated("md5").sum())
    df = fn.drop(df, conflict, "Кластер копій з різними мітками", "мітка неоднозначна - видалити весь кластер")
    keep_first = df.sort_values("image_file").drop_duplicates("dup_cluster").image_file
    df = fn.drop(df, ~df.image_file.isin(keep_first), "Зайва копія (точна або майже)",
                 f"точні та майже-копії ({len(pairs)} пар майже-копій), залишено по одній")

    print("9. Розбиття ...", flush=True)
    fr = (0.70, 0.15, 0.15)
    df["split"] = stratified_split(df, fr, a.seed, ["label", "camera_from_name"])
    fn.note("Стратифіковане розбиття 70/15/15", len(df),
            ", ".join(f"{k}: {v}" for k, v in df.split.value_counts().items()))

    print("10. Підозрілі мітки (out-of-fold) ...", flush=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    df = df.reset_index(drop=True)
    X = np.stack([images[f] for f in df.image_file])
    F = random_conv_features(X)
    y = df.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced"))
    P = cross_val_predict(clf, F, y, cv=StratifiedKFold(5, shuffle=True, random_state=a.seed), method="predict_proba")
    df["p_given_label"] = P[np.arange(len(y)), y]
    df["model_suggests"] = [CLASSES[i] for i in P.argmax(1)]
    suspicious = df.p_given_label < a.noise_threshold
    review = df[suspicious & (df.split != "train")]
    review[["image_file", "split", "label", "model_suggests", "p_given_label", "annotator", "camera_from_name"]] \
        .sort_values("p_given_label").to_csv(os.path.join(a.out, "review_queue.csv"), index=False, encoding="utf-8")
    df = fn.drop(df, suspicious & (df.split == "train"), "Підозріла мітка в train",
                 f"out-of-fold p(мітка) < {a.noise_threshold}; у val/test {len(review)} кадрів -> review_queue.csv")

    print("11. Метадані ...", flush=True)
    sp = df.line_speed.where((df.line_speed >= 0.5) & (df.line_speed <= 4.0))
    meta_fix = {"line_speed_to_null": int(df.line_speed.notna().sum() - sp.notna().sum()),
                "comma_decimal_fixed": int(df.line_speed_mps.fillna("").str.contains(",").sum()),
                "dates_parsed": int(df.captured_at_parsed.notna().sum()),
                "dates_missing": int(df.captured_at_parsed.isna().sum())}
    fn.note("Очищення метаданих", len(df), json.dumps(meta_fix, ensure_ascii=False))

    # ----------------------------------------------------------------- 12. запис
    df["label_id"] = y_new = df.label.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    srng = np.random.default_rng(a.seed + 1)
    ftr, fva = [float(v) for v in a.search_frac.split(",")]
    df["in_search_subset"] = False
    for (sp_, _), g in df[df.split.isin(["train", "val"])].groupby(["split", "label"]):
        k = max(5, int(round(len(g) * (ftr if sp_ == "train" else fva))))
        df.loc[srng.choice(g.index, min(k, len(g)), replace=False), "in_search_subset"] = True
    df = df.reset_index(drop=True)
    df["id"] = np.arange(len(df))
    X = np.stack([images[f] for f in df.image_file])
    yv = df.label_id.to_numpy().astype(np.int64)
    arrays = {}
    for s in ["train", "val", "test"]:
        m = (df.split == s).to_numpy()
        arrays[f"x_{s}"], arrays[f"y_{s}"], arrays[f"id_{s}"] = X[m], yv[m], df.id.to_numpy()[m]
    for s in ["train", "val"]:
        m = ((df.split == s) & df.in_search_subset).to_numpy()
        arrays[f"x_search_{s}"], arrays[f"y_search_{s}"], arrays[f"id_search_{s}"] = X[m], yv[m], df.id.to_numpy()[m]
    np.savez_compressed(os.path.join(a.out, "synthsteel6_64.npz"), **arrays)

    meta = pd.DataFrame({
        "id": df.id, "source_file": df.image_file, "split": df.split, "label": df.label_id, "class_name": df.label,
        "class_name_ua": df.label.map(CLASSES_UA), "camera_id": df.camera_from_name, "annotator": df.annotator,
        "captured_at": df.captured_at_parsed.dt.strftime("%Y-%m-%d %H:%M:%S"), "line_speed_mps": sp.round(3),
        "calibrated": df.calibrated, "format_fixed": ~((df["mode"] == "L") & (df.width == 64) & (df.height == 64)),
        "orig_mode": df["mode"], "orig_w": df.width.astype(int), "orig_h": df.height.astype(int),
        "p_given_label": df.p_given_label.round(4), "in_search_subset": df.in_search_subset})
    meta.to_csv(os.path.join(a.out, "metadata.csv"), index=False, encoding="utf-8")

    tr = df.split == "train"
    counts = df[tr].label.value_counts().reindex(CLASSES)
    w = (len(df[tr]) / (len(CLASSES) * counts)).round(4)
    xtr = arrays["x_train"].astype(np.float64) / 255.0
    info = {"name": "SynthSteel-6", "version": "2.0 (очищено з SynthSteel-6-raw)", "seed": a.seed,
            "image_size": [64, 64], "channels": 1, "dtype": "uint8", "classes": CLASSES, "classes_ua": CLASSES_UA,
            "total": int(len(df)), "split_counts": {k: int(v) for k, v in df.split.value_counts().items()},
            "class_counts": {s: df[df.split == s].label.value_counts().reindex(CLASSES).astype(int).to_dict()
                             for s in ["train", "val", "test"]},
            "class_weights": w.to_dict(),
            "search_subset_counts": {k: int(v) for k, v in df[df.in_search_subset].split.value_counts().items()},
            "train_mean": round(float(xtr.mean()), 6), "train_std": round(float(xtr.std()), 6),
            "camera_calibration": {"camera": "cam3", "gain": round(gain, 4), "offset": round(offset, 2)},
            "generator": "data_tools/make_raw_dataset.py -> prepare_data.py"}
    with open(os.path.join(a.out, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # ---------------------------------------------------- оцінка якості очистки (синтетика)
    quality = None
    truth_p = os.path.join(a.raw, "_truth", "ground_truth.csv")
    if os.path.exists(truth_p):
        gt = pd.read_csv(truth_p, keep_default_na=False)
        gt["issues"] = gt.issues.fillna("")
        kept = set(df.image_file)
        rows = []
        kinds = sorted({x for s in gt.issues for x in s.split(";") if x})
        for k in kinds:
            sub = gt[gt.issues.str.split(";").map(lambda l: k in l)]
            n_k = len(sub)
            removed = int((~sub.image_file.isin(kept)).sum())
            rows.append({"issue": k, "n": n_k, "removed": removed, "kept": n_k - removed})
        clean_items = gt[gt.issues == ""]
        clean_removed = int((~clean_items.image_file.isin(kept)).sum())
        g2 = gt.set_index("image_file")
        kept_df = df.set_index("image_file")
        wrong = int((kept_df.label != g2.loc[kept_df.index, "true_class"]).sum())
        quality = {"by_issue": rows, "clean_items": len(clean_items), "clean_removed": clean_removed,
                   "final_label_noise": wrong, "final_label_noise_rate": round(wrong / len(df), 4),
                   "final_label_noise_by_split": {s: int((kept_df[kept_df.split == s].label !=
                                                          g2.loc[kept_df[kept_df.split == s].index, "true_class"]).sum())
                                                  for s in ["train", "val", "test"]},
                   "raw_label_noise_rate": round(float((gt.annotated_class != gt.true_class).mean()), 4)}

    log = {"funnel": [{"step": s, "remaining": r, "removed": d, "comment": c} for s, r, d, c in fn.steps],
           "format_fixed": n_format_fixed, "near_duplicate_pairs": len(pairs), "metadata": meta_fix,
           "review_queue": int(len(review)), "quality_vs_truth": quality, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "cleaning_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2, default=str)
    write_report(log, info, a.out)
    print(f"Чистий датасет: {len(df)} зображень -> {a.out} ({time.time() - t0:.0f} c)")


def write_report(log, info, out):
    L = ["# Звіт про очистку даних (ETL): SynthSteel-6-raw → SynthSteel-6\n",
         "## Воронка очистки\n", "| Крок | Видалено | Залишилось | Коментар |", "|---|---|---|---|"]
    for s in log["funnel"]:
        L.append(f"| {s['step']} | {s['removed'] or ''} | {s['remaining']} | {s['comment']} |")
    L += ["", "## Результат\n", "| Розбиття | " + " | ".join(info["classes"]) + " | Усього |",
          "|---" * (len(info["classes"]) + 2) + "|"]
    for s in ["train", "val", "test"]:
        c = info["class_counts"][s]
        L.append(f"| {s} | " + " | ".join(str(c[k]) for k in info["classes"]) + f" | {sum(c.values())} |")
    L += ["", "Ваги класів для функції втрат (обернені до частоти в train): " +
          ", ".join(f"{k} {v}" for k, v in info["class_weights"].items()) + ".",
          f"\nКалібрування cam3: x' = {info['camera_calibration']['gain']}·x "
          f"{info['camera_calibration']['offset']:+}.", ""]
    q = log["quality_vs_truth"]
    if q:
        L += ["## Наскільки добре очистка знайшла проблеми (перевірка за `_truth/`)\n",
              "Для синтетичних даних відомо, які проблеми внесено. Це дозволяє виміряти повноту очистки.\n",
              "| Внесена проблема | Кадрів | Видалено | Залишено |", "|---|---|---|---|"]
        for r in q["by_issue"]:
            L.append(f"| {r['issue']} | {r['n']} | {r['removed']} | {r['kept']} |")
        L += ["",
              f"- Кадрів без жодної проблеми: {q['clean_items']}, з них видалено помилково: **{q['clean_removed']}** "
              "(переважно складні кадри, які фільтр шуму міток прийняв за помилкові).",
              "- `camera_drift`, `size_*`, `rgb` **не видаляються, а виправляються** (калібрування, перетворення формату).",
              f"- Шум у мітках: було **{q['raw_label_noise_rate']:.1%}** серед сирих даних, у чистому датасеті "
              f"**{q['final_label_noise_rate']:.1%}** (за вибірками: {q['final_label_noise_by_split']}). "
              "Решта шуму залишається, як і в реальних даних. Навчання пом'якшує його label smoothing, а "
              "підозрілі кадри val/test передані на перевірку (`review_queue.csv`).", ""]
    with open(os.path.join(out, "CLEANING_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
