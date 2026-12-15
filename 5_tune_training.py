"""
Крок 5. Підбір налаштувань швидкого навчання кандидатів (до запуску пошуку).

Під час пошуку кожна мережа вчиться лише кілька епох на частині train, тому треба переконатися,
що за цей час вона встигає навчитися і мережі можна порівнювати між собою.
Порівнюємо розмір партії, к-сть епох, нормалізацію зображень, learning rate і ваги класів.

Запуск:  python 5_tune_training.py      (~15 хв на CPU)
"""
import time

import pandas as pd

from src.data import get_loaders
from src.model import SearchedCNN
from src.search_space import Architecture, Stage
from src.train import set_seed, train_model

# «середня» мережа для експерименту
arch = Architecture(stem_channels=16, stages=[Stage("mbconv", 2, 16, 3, 3, True),
                                              Stage("dsconv", 2, 32, 3, 1, False),
                                              Stage("mbconv", 2, 48, 3, 6, True)], lr=3e-3)

experiments = [
    # назва,                                   batch, епохи, на кожен кадр, lr x, ваги класів, повний train
    ("batch 128, 4 епохи",                     128, 4, False, 1, True, False),
    ("batch 32, 8 епох",                       32, 8, False, 1, True, False),
    ("+ стандартизація кожного кадру",         32, 8, True, 1, True, False),
    ("+ без ваг класів",                       32, 8, True, 1, False, False),
    ("+ learning rate x3",                     32, 8, True, 3, True, False),
    ("повний train, batch 64, 15 епох",        64, 15, True, 1, True, True),
]

rows = []
for name, batch, epochs, per_image, lr_mult, weights, full in experiments:
    set_seed(0)
    loaders = get_loaders("synth", search=not full, batch_size=batch, per_image=per_image,
                          use_class_weights=weights)
    start = time.time()
    result = train_model(SearchedCNN(arch), loaders, epochs=epochs, lr=arch.lr * lr_mult, restore_best=False)
    rows.append({"налаштування": name, "val bacc": round(result["val_bacc"], 3),
                 "train acc": round(result["history"]["accuracy"][-1], 3), "час, с": round(time.time() - start)})
    print(rows[-1])

print(pd.DataFrame(rows).to_string(index=False))
