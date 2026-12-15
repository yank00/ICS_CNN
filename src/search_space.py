"""Простір пошуку архітектур та кодування архітектури вектором (геномом)."""
import hashlib
import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np

# можливі значення параметрів архітектури
STEM_CHANNELS = [8, 12, 16, 24, 32]
CHANNELS = [8, 12, 16, 24, 32, 48, 64, 96]
BLOCK_TYPES = ["conv", "dsconv", "mbconv"]
N_BLOCKS = [1, 2, 3]
KERNELS = [3, 5]
EXPANSIONS = [1, 3, 6]          # лише для mbconv
SE_OPTIONS = [False, True]
DROPOUT = [0.0, 0.1, 0.2, 0.3]
N_STAGES = [1, 2, 3, 4]
LR_RANGE = (3e-3, 2.5e-2)       # learning rate шукаємо в лог-шкалі

MAX_STAGES = 4
GENES_PER_STAGE = 6             # тип, к-сть блоків, канали, ядро, розширення, SE
GENOME_DIM = 2 + GENES_PER_STAGE * MAX_STAGES + 2   # 28


@dataclass
class Stage:
    block: str
    n_blocks: int
    channels: int
    kernel: int
    expansion: int
    se: bool


@dataclass
class Architecture:
    stem_channels: int
    stages: list = field(default_factory=list)
    dropout: float = 0.0
    lr: float = 3e-3
    in_channels: int = 1
    input_size: int = 64
    num_classes: int = 6

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Architecture":
        d = dict(d)
        d["stages"] = [Stage(**s) for s in d["stages"]]
        return Architecture(**d)

    @property
    def key(self) -> str:
        """Унікальний ідентифікатор архітектури (для кешу та бази результатів)."""
        d = self.to_dict()
        d["lr"] = round(math.log10(d["lr"]), 2)
        s = json.dumps(d, sort_keys=True)
        return hashlib.sha1(s.encode()).hexdigest()[:16]

    def short(self) -> str:
        """Короткий запис, напр. 'stem16 | mb2x32k3e6+SE | ds1x48k5'."""
        names = {"conv": "cv", "dsconv": "ds", "mbconv": "mb"}
        parts = [f"stem{self.stem_channels}"]
        for s in self.stages:
            text = f"{names[s.block]}{s.n_blocks}x{s.channels}k{s.kernel}"
            if s.block == "mbconv":
                text += f"e{s.expansion}"
            if s.se:
                text += "+SE"
            parts.append(text)
        return " | ".join(parts)


def pick(options: list, gene: float):
    """Перетворює ген з [0, 1] на один з дискретних варіантів."""
    gene = float(np.clip(gene, 0.0, 1.0))
    return options[min(int(gene * len(options)), len(options) - 1)]


def decode(x: np.ndarray, num_classes: int = 6, input_size: int = 64, in_channels: int = 1) -> Architecture:
    """Геном x (28 чисел з [0, 1]) -> архітектура мережі."""
    x = np.asarray(x, dtype=float)
    n_stages = pick(N_STAGES, x[1])
    stages = []
    for s in range(n_stages):
        g = x[2 + s * GENES_PER_STAGE: 2 + (s + 1) * GENES_PER_STAGE]
        block = pick(BLOCK_TYPES, g[0])
        stages.append(Stage(
            block=block,
            n_blocks=pick(N_BLOCKS, g[1]),
            channels=pick(CHANNELS, g[2]),
            kernel=pick(KERNELS, g[3]),
            expansion=pick(EXPANSIONS, g[4]) if block == "mbconv" else 1,
            se=pick(SE_OPTIONS, g[5]),
        ))
    lo, hi = math.log10(LR_RANGE[0]), math.log10(LR_RANGE[1])
    lr = 10 ** (lo + float(np.clip(x[-1], 0, 1)) * (hi - lo))
    return Architecture(stem_channels=pick(STEM_CHANNELS, x[0]), stages=stages, dropout=pick(DROPOUT, x[-2]),
                        lr=float(lr), in_channels=in_channels, input_size=input_size, num_classes=num_classes)


def search_space_size() -> float:
    """Кількість різних структур мереж (без урахування learning rate)."""
    per_stage = (2 * len(N_BLOCKS) * len(CHANNELS) * len(KERNELS) * len(SE_OPTIONS)
                 + len(N_BLOCKS) * len(CHANNELS) * len(KERNELS) * len(EXPANSIONS) * len(SE_OPTIONS))
    return float(len(STEM_CHANNELS) * sum(per_stage ** n for n in N_STAGES) * len(DROPOUT))
