"""
Крок 4b. Чи допомагає очистка: одна й та сама CNN навчається на train без очистки і на очищеному train
і перевіряється на тих самих тестових кадрах з еталонними мітками.

Без очистки:  копії, шум у мітках, некалібрована камера cam3 (val/test - ті самі кадри без калібрування).
З очисткою:   train після кроку 4 (val/test - відкалібровані).

Запуск:  python 4b_cleaning_effect.py      (~20-30 хв на CPU)
"""
import json

import pandas as pd

from src.data import get_loaders
from src.experiment import evaluate_on
from src.model import SearchedCNN
from src.search_space import Architecture, Stage
from src.train import set_seed, train_model

# та сама «середня» мережа, що й у кроці 5
ARCH = Architecture(stem_channels=16, stages=[Stage("mbconv", 2, 16, 3, 3, True),
                                              Stage("dsconv", 2, 32, 3, 1, False),
                                              Stage("mbconv", 2, 48, 3, 6, True)], lr=9e-3)
EPOCHS = 25
SEEDS = (0, 1, 2)


def main():
    rows = []
    for variant, dirty in [("без очистки", True), ("з очисткою", False)]:
        for seed in SEEDS:
            set_seed(seed)
            loaders = get_loaders("synth", batch_size=64, seed=seed, dirty=dirty)
            model = SearchedCNN(ARCH)
            result = train_model(model, loaders, epochs=EPOCHS, lr=ARCH.lr, progress=False)
            test = evaluate_on(model, loaders["test"], 6)
            rows.append({"варіант": variant, "seed": seed, "train": len(loaders["train"].dataset),
                         "val bacc": round(result["val_bacc"], 4), "test bacc": round(test["bacc"], 4),
                         "test macro-F1": round(test["f1"], 4), "recall crack": round(test["recall"][2], 4)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    summary = df.groupby("варіант")[["test bacc", "test macro-F1", "recall crack"]].agg(["mean", "std"]).round(4)
    print(summary.to_string())
    df.to_csv("results/cleaning_effect.csv", index=False, encoding="utf-8-sig")
    with open("results/cleaning_effect.json", "w", encoding="utf-8") as f:
        json.dump({"arch": ARCH.short(), "epochs": EPOCHS, "runs": rows}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
