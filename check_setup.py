"""Перевірка середовища: бібліотеки, дані, відповідність підрахунку ресурсів реальним моделям, пробне навчання."""
import time

import numpy as np
import torch

from src.baselines import count_macs, mobilenet_v3_small
from src.data import get_loaders
from src.model import SearchedCNN, count_params
from src.resources import count_resources
from src.search_space import GENOME_DIM, Architecture, Stage, decode
from src.train import measure_latency, train_model

print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| потоків CPU:", torch.get_num_threads())

# 1. підрахунок параметрів має збігатися з реальною моделлю
rng = np.random.default_rng(0)
mismatches = 0
for _ in range(300):
    arch = decode(rng.random(GENOME_DIM))
    if count_params(SearchedCNN(arch)) != count_resources(arch)["params"]:
        mismatches += 1
    if count_macs(SearchedCNN(arch)) != count_resources(arch)["macs"]:
        mismatches += 1
print("Незбігів у кількості параметрів і MACs:", mismatches)
print("MobileNetV3-Small:", count_macs(mobilenet_v3_small(6)), "MACs")

# 2. дані
for name in ["synth", "neu"]:
    loaders = get_loaders(name)
    x, y = next(iter(loaders["train"]))
    print(name, "| train:", len(loaders["train"].dataset), "val:", len(loaders["val"].dataset),
          "test:", len(loaders["test"].dataset),
          "holdout:", len(loaders["holdout"].dataset) if "holdout" in loaders else "-", "| batch:", tuple(x.shape))

# 3. пробне навчання
arch = Architecture(stem_channels=16, stages=[Stage("dsconv", 2, 32, 3, 1, True), Stage("mbconv", 2, 48, 3, 3, True)],
                    lr=9e-3)
start = time.time()
result = train_model(SearchedCNN(arch), get_loaders("synth", search=True), epochs=2, lr=arch.lr)
print(f"2 епохи: val bacc={result['val_bacc']:.3f}, {time.time() - start:.0f} c; "
      f"затримка {measure_latency(SearchedCNN(arch)):.2f} мс")
print("OK" if mismatches == 0 else "Є ПРОБЛЕМИ")
