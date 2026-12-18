"""
Багатокритеріальний пошук архітектури:
    ImprovedCuckooSearch  - Improved Cuckoo Search (ICS), основний алгоритм;
    CuckooSearch          - класичний Cuckoo Search (Yang & Deb), для порівняння;
    RandomSearch          - випадковий пошук, для порівняння;
    StratifiedRandomSearch - випадковий пошук, рівномірно стратифікований за MACs;
    NSGA2                 - генетичний алгоритм NSGA-II (Deb et al., 2002).
Абляції ICS: «ICS-noOBL» (випадкова початкова популяція) і «ICS-noRepair» (без ремонту кандидатів).

Бюджет усіх алгоритмів однаковий - кількість навчених мереж.

Що змінено в ICS порівняно з класичним CS:
    1) початкова популяція: протилежне навчання (OBL) + рівномірне покриття діапазону MACs;
    2) крок польоту Леві alpha(t) зменшується з часом;
    3) частка покинутих гнізд pa(t) зменшується з часом;
    4) «найкраще» гніздо обирається з Парето-архіву турніром за crowding distance;
    5) покидаються найгірші гнізда (а не випадкові);
    6) кандидати, що порушують обмеження або вже перевірені, перегенеровуються без навчання;
    7) схрещування: змінюється лише частина генів CR(t);
    8) з імовірністю p_archive новий крок робиться від мережі з архіву.
"""
import math
import time
from dataclasses import dataclass

import numpy as np

from .pareto import crowding_distance, dominates, hypervolume, non_dominated_sort, normalize
from .resources import check_constraints, count_resources
from .search_space import GENOME_DIM, decode

PENALTY = 1e9   # значення цілей для мереж, що порушують обмеження


@dataclass
class Solution:
    x: np.ndarray        # геном
    F: np.ndarray        # значення цілей
    info: dict           # архітектура, ресурси, точність
    feasible: bool = True
    violation: float = 0.0


class ArchitectureProblem:
    """Задача: перетворює геном у мережу, рахує ресурси, навчає (через evaluate_fn) і повертає цілі."""

    def __init__(self, evaluate_fn, objectives=("error", "macs"), constraints=None, num_classes=6):
        self.evaluate_fn = evaluate_fn          # arch -> {"val_acc", "val_bacc", "latency_ms", ...}
        self.objectives = list(objectives)
        self.constraints = {k: v for k, v in (constraints or {}).items() if v}
        self.num_classes = num_classes
        self.cache = {}                          # вже навчені архітектури
        self.n_trained = 0
        self.n_evaluated = 0
        self.n_infeasible = 0
        self.bounds = self.estimate_bounds()

    def decode(self, x):
        return decode(x, num_classes=self.num_classes)

    def estimate_bounds(self, n_samples=1500):
        """Межі цілей для нормалізації (оцінюємо на випадкових архітектурах)."""
        rng = np.random.default_rng(999)
        values = {"params": [], "macs": [], "peak_act_kb": []}
        for _ in range(n_samples):
            res = count_resources(self.decode(rng.random(GENOME_DIM)))
            for k in values:
                values[k].append(res[k])
        bounds = {"error": (0.0, 1.0), "latency_ms": (0.02, 200.0)}
        for k, v in values.items():
            hi = self.constraints.get(k, max(v))
            bounds[k] = (min(v) * 0.8, max(min(hi, max(v)), min(v) * 2))
        return bounds

    def check(self, x):
        """Аналіз без навчання: архітектура, ресурси, чи виконано обмеження."""
        arch = self.decode(x)
        res = count_resources(arch)
        feasible, violation = check_constraints(res, self.constraints)
        return arch, res, feasible, violation

    def evaluate(self, x) -> Solution:
        arch, res, feasible, violation = self.check(x)
        self.n_evaluated += 1
        info = {"arch_key": arch.key, "arch": arch.to_dict(), "arch_short": arch.short(), **res,
                "feasible": feasible, "violation": violation, "cached": False}
        if not feasible:
            self.n_infeasible += 1
            return Solution(np.array(x), np.full(len(self.objectives), PENALTY * (1 + violation)), info,
                            False, violation)
        if arch.key in self.cache:
            info.update(self.cache[arch.key])
            info["cached"] = True
        else:
            result = dict(self.evaluate_fn(arch))
            result["error"] = 1.0 - result.get("val_bacc", result["val_acc"])
            self.cache[arch.key] = result
            self.n_trained += 1
            info.update(result)
        F = np.array([float(info[o]) for o in self.objectives])
        return Solution(np.array(x), F, info)

    def hypervolume(self, solutions) -> float:
        F = [s.F for s in solutions if s.feasible]
        if not F:
            return 0.0
        F = normalize(np.array(F), self.objectives, self.bounds)
        return hypervolume(F, np.full(len(self.objectives), 1.1))


# ----------------------------------------------------------------------------- допоміжні функції
def levy_flight(rng, size, beta=1.5):
    """Крок Леві за алгоритмом Мантеньї."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / beta)


def reflect(x):
    """Повертає точку в межі [0, 1] відбиттям від стінок."""
    x = np.mod(x, 2.0)
    return np.where(x > 1.0, 2.0 - x, x).clip(0.0, 1.0)


def not_worse(a: Solution, b: Solution) -> bool:
    """a не гірше за b (з урахуванням обмежень)."""
    if a.feasible != b.feasible:
        return a.feasible
    if not a.feasible:
        return a.violation <= b.violation
    return not dominates(b.F, a.F)


def better(a: Solution, b: Solution) -> bool:
    """a строго краще за b (з урахуванням обмежень)."""
    if a.feasible != b.feasible:
        return a.feasible
    if not a.feasible:
        return a.violation < b.violation
    return dominates(a.F, b.F)


# ----------------------------------------------------------------------------- базовий клас
class BaseSearch:
    name = "base"

    def __init__(self, problem: ArchitectureProblem, budget=60, pop_size=10, archive_size=40, seed=0,
                 callback=None):
        self.problem = problem
        self.budget = budget
        self.n = pop_size
        self.archive_size = archive_size
        self.rng = np.random.default_rng(seed)
        self.callback = callback            # функція, що отримує події пошуку (для логів і бази)
        self.archive = []                   # поточний фронт Парето
        self.history = []
        self.generation = 0
        self.start_time = time.time()

    def finished(self) -> bool:
        p = self.problem
        return p.n_trained >= self.budget or p.n_evaluated >= self.budget * 30

    def send(self, event, **data):
        if self.callback:
            self.callback({"event": event, "algorithm": self.name, "generation": self.generation,
                           "n_trained": self.problem.n_trained, "n_evaluated": self.problem.n_evaluated,
                           "budget": self.budget, **data})

    def evaluate(self, x, phase) -> Solution:
        s = self.problem.evaluate(x)
        self.update_archive(s)
        # гіпероб'єм архіву після кожної оцінки і повний час від старту пошуку
        self.send("eval", phase=phase, solution=s, hv=self.problem.hypervolume(self.archive),
                  elapsed_s=round(time.time() - self.start_time, 2))
        return s

    def update_archive(self, s: Solution):
        pool = self.archive + ([s] if s.feasible else [])
        unique = {}
        for sol in pool:
            unique.setdefault(sol.info["arch_key"], sol)
        pool = list(unique.values())
        front = non_dominated_sort(np.array([sol.F for sol in pool]))[0]
        pool = [pool[i] for i in front]
        while len(pool) > self.archive_size:
            cd = crowding_distance(np.array([sol.F for sol in pool]))
            pool.pop(int(np.argmin(cd)))
        self.archive = pool

    def end_generation(self):
        info = {"generation": self.generation, "n_trained": self.problem.n_trained,
                "n_evaluated": self.problem.n_evaluated, "n_infeasible": self.problem.n_infeasible,
                "archive_size": len(self.archive), "hv": self.problem.hypervolume(self.archive),
                "elapsed_s": round(time.time() - self.start_time, 2)}
        self.history.append(info)
        self.send("generation", **info)
        self.generation += 1

    def random_genome(self):
        return self.rng.random(GENOME_DIM)


# ----------------------------------------------------------------------------- випадковий пошук
class RandomSearch(BaseSearch):
    name = "Random"

    def run(self):
        while not self.finished():
            for _ in range(self.n):
                if self.finished():
                    break
                self.evaluate(self.random_genome(), "random")
            self.end_generation()
        return self.archive


# ----------------------------------------------------------------------------- стратифікований випадковий пошук
class StratifiedRandomSearch(BaseSearch):
    """Випадкові мережі, але рівномірно по діапазону MACs: логарифмічна шкала MACs ділиться на pop_size
    страт, і в кожному поколінні з кожної страти береться одна допустима ще не навчена мережа."""
    name = "Random-MACs"

    def sample_in(self, lo, hi, tries=400):
        for _ in range(tries):
            x = self.random_genome()
            arch, res, feasible, _ = self.problem.check(x)
            if feasible and arch.key not in self.problem.cache and lo <= math.log10(res["macs"]) < hi:
                return x
        return self.random_genome()

    def run(self):
        lo, hi = self.problem.bounds["macs"]
        edges = np.linspace(math.log10(lo), math.log10(hi), self.n + 1)
        while not self.finished():
            for k in self.rng.permutation(self.n):
                if self.finished():
                    break
                self.evaluate(self.sample_in(edges[k], edges[k + 1]), "random")
            self.end_generation()
        return self.archive


# ----------------------------------------------------------------------------- NSGA-II
class NSGA2(BaseSearch):
    """NSGA-II: бінарний турнір за рангом і crowding distance, SBX-схрещування, поліноміальна мутація,
    відбір (μ + λ) за недомінованим сортуванням."""
    name = "NSGA-II"

    def __init__(self, *args, eta_c=15.0, eta_m=20.0, p_cross=0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.eta_c, self.eta_m, self.p_cross = eta_c, eta_m, p_cross
        self.p_mut = 1.0 / GENOME_DIM

    def rank_crowding(self, pop):
        F = np.array([s.F for s in pop])
        rank, cd = np.zeros(len(pop)), np.zeros(len(pop))
        for k, front in enumerate(non_dominated_sort(F)):
            rank[front] = k
            cd[front] = crowding_distance(F[front])
        return rank, cd

    def tournament(self, pop, rank, cd):
        i, j = self.rng.choice(len(pop), 2, replace=False)
        if rank[i] != rank[j]:
            return pop[i] if rank[i] < rank[j] else pop[j]
        return pop[i] if cd[i] >= cd[j] else pop[j]

    def sbx(self, p1, p2):
        c1, c2 = p1.copy(), p2.copy()
        if self.rng.random() > self.p_cross:
            return c1, c2
        for k in range(GENOME_DIM):
            if self.rng.random() < 0.5 and abs(p1[k] - p2[k]) > 1e-9:
                u = self.rng.random()
                beta = (2 * u) ** (1 / (self.eta_c + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (self.eta_c + 1))
                c1[k] = 0.5 * ((1 + beta) * p1[k] + (1 - beta) * p2[k])
                c2[k] = 0.5 * ((1 - beta) * p1[k] + (1 + beta) * p2[k])
        return c1.clip(0, 1), c2.clip(0, 1)

    def mutate(self, x):
        x = x.copy()
        for k in range(GENOME_DIM):
            if self.rng.random() < self.p_mut:
                u = self.rng.random()
                if u < 0.5:
                    delta = (2 * u + (1 - 2 * u) * (1 - x[k]) ** (self.eta_m + 1)) ** (1 / (self.eta_m + 1)) - 1
                else:
                    delta = 1 - (2 * (1 - u) + 2 * (u - 0.5) * x[k] ** (self.eta_m + 1)) ** (1 / (self.eta_m + 1))
                x[k] = x[k] + delta
        return x.clip(0, 1)

    def run(self):
        pop = [self.evaluate(self.random_genome(), "init") for _ in range(self.n)]
        self.end_generation()
        while not self.finished():
            rank, cd = self.rank_crowding(pop)
            children = []
            while len(children) < self.n and not self.finished():
                p1, p2 = self.tournament(pop, rank, cd), self.tournament(pop, rank, cd)
                for c in self.sbx(p1.x, p2.x):
                    if len(children) < self.n and not self.finished():
                        children.append(self.evaluate(self.mutate(c), "offspring"))
            union = pop + children
            rank, cd = self.rank_crowding(union)
            order = sorted(range(len(union)), key=lambda i: (rank[i], -cd[i]))
            pop = [union[i] for i in order[:self.n]]
            self.end_generation()
        return self.archive


# ----------------------------------------------------------------------------- класичний CS
class CuckooSearch(BaseSearch):
    name = "CS"

    def __init__(self, *args, alpha=0.1, pa=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.pa = pa

    def run(self):
        nests = [self.evaluate(self.random_genome(), "init") for _ in range(self.n)]
        self.end_generation()
        while not self.finished():
            # польоти Леві навколо випадкового рішення з фронту
            for i in range(len(nests)):
                if self.finished():
                    break
                best = self.archive[self.rng.integers(len(self.archive))] if self.archive else nests[i]
                step = self.alpha * levy_flight(self.rng, GENOME_DIM) * (nests[i].x - best.x)
                new = self.evaluate(reflect(nests[i].x + step * self.rng.normal(size=GENOME_DIM)), "levy")
                j = self.rng.integers(len(nests))
                if better(new, nests[j]):
                    nests[j] = new
            # частка pa гнізд «виявляється» і замінюється
            perm1, perm2 = self.rng.permutation(len(nests)), self.rng.permutation(len(nests))
            for i in range(len(nests)):
                if self.finished():
                    break
                if self.rng.random() < self.pa:
                    x = nests[i].x + self.rng.random() * (nests[perm1[i]].x - nests[perm2[i]].x)
                    new = self.evaluate(reflect(x), "abandon")
                    if not_worse(new, nests[i]):
                        nests[i] = new
            self.end_generation()
        return self.archive


# ----------------------------------------------------------------------------- Improved CS
class ImprovedCuckooSearch(BaseSearch):
    name = "ICS"

    def __init__(self, *args, alpha_max=0.35, alpha_min=0.02, pa_max=0.4, pa_min=0.1,
                 cr_max=0.6, cr_min=0.1, p_archive=0.5, use_obl=True, use_repair=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_obl, self.use_repair = use_obl, use_repair     # для абляцій
        self.alpha_max, self.alpha_min = alpha_max, alpha_min
        self.pa_max, self.pa_min = pa_max, pa_min
        self.cr_max, self.cr_min = cr_max, cr_min
        self.p_archive = p_archive
        self.n_repairs = 0

    # 2, 3, 7: параметри залежать від частки витраченого бюджету t
    def t(self):
        return min(1.0, self.problem.n_trained / self.budget)

    def alpha(self):
        return self.alpha_max * (self.alpha_min / self.alpha_max) ** self.t()

    def pa(self):
        return self.pa_max - (self.pa_max - self.pa_min) * self.t()

    def cr(self):
        return self.cr_max - (self.cr_max - self.cr_min) * self.t()

    def init_population(self):
        """1: OBL - генеруємо точки та протилежні до них (1 - x), відбираємо допустимі
        мережі рівномірно від найменших до найбільших за MACs."""
        if not self.use_obl:
            return [self.random_genome() for _ in range(self.n)]
        X = self.rng.random((self.n * 6, GENOME_DIM))
        X = np.vstack([X, 1.0 - X])
        candidates = []
        for x in X:
            arch, res, feasible, violation = self.problem.check(x)
            candidates.append((x, res["macs"], feasible, violation, arch.key))
        good = [c for c in candidates if c[2]]
        if len(good) < self.n:
            good = sorted(candidates, key=lambda c: c[3])[:self.n]
        seen, unique = set(), []
        for c in sorted(good, key=lambda c: c[1]):
            if c[4] not in seen:
                seen.add(c[4])
                unique.append(c)
        idx = np.unique(np.round(np.linspace(0, len(unique) - 1, self.n)).astype(int))
        population = [unique[i][0] for i in idx]
        while len(population) < self.n:
            population.append(self.random_genome())
        return population

    def leader(self, exclude=None):
        """4: турнір двох випадкових рішень з архіву, перемагає більш «самотнє»."""
        pool = [s for s in self.archive if s.info["arch_key"] != exclude] or self.archive
        if not pool:
            return None
        if len(pool) == 1:
            return pool[0]
        cd = crowding_distance(np.array([s.F for s in pool]))
        i, j = self.rng.choice(len(pool), 2, replace=False)
        return pool[i] if cd[i] >= cd[j] else pool[j]

    def crossover(self, base, trial):
        """7: з trial беремо лише частку CR генів (мінімум один)."""
        mask = self.rng.random(GENOME_DIM) < self.cr()
        mask[self.rng.integers(GENOME_DIM)] = True
        out = base.copy()
        out[mask] = trial[mask]
        return out

    def repair(self, make_candidate):
        """6: перегенеруємо кандидата, якщо він порушує обмеження або вже навчений."""
        x = make_candidate()
        if not self.use_repair:
            return x
        for _ in range(12):
            arch, res, feasible, violation = self.problem.check(x)
            if feasible and arch.key not in self.problem.cache:
                return x
            self.n_repairs += 1
            x = make_candidate()
        return x

    def ranks(self, nests):
        """Ранг гнізда: номер фронту, а всередині фронту - за crowding distance (менше = краще)."""
        F = np.array([s.F for s in nests])
        r = np.zeros(len(nests))
        for k, front in enumerate(non_dominated_sort(F)):
            cd = crowding_distance(F[front])
            cd = np.where(np.isinf(cd), 1e6, cd)
            r[front] = k - cd / (cd.max() + 1e-9) * 0.5
        return r

    def run(self):
        nests = [self.evaluate(x, "init") for x in self.init_population()]
        self.end_generation()
        while not self.finished():
            a = self.alpha()
            # польоти Леві
            for i in range(len(nests)):
                if self.finished():
                    break
                lead = self.leader(exclude=nests[i].info["arch_key"])
                base = nests[i].x
                if self.archive and self.rng.random() < self.p_archive:      # 8
                    base = self.leader().x

                def make_candidate():
                    diff = base - lead.x if lead is not None else self.rng.normal(0, 0.5, GENOME_DIM)
                    if np.linalg.norm(diff) < 1e-6:
                        diff = self.rng.normal(0, 0.5, GENOME_DIM)
                    trial = reflect(base + a * levy_flight(self.rng, GENOME_DIM) * diff
                                    + a * 0.2 * self.rng.normal(size=GENOME_DIM))
                    return self.crossover(base, trial)

                new = self.evaluate(self.repair(make_candidate), "levy")
                if not_worse(new, nests[i]):
                    nests[i] = new
                else:
                    j = self.rng.integers(len(nests))
                    if better(new, nests[j]):
                        nests[j] = new
            # 5: замінюємо частку pa найгірших гнізд
            n_abandon = int(round(self.pa() * len(nests)))
            if n_abandon > 0 and not self.finished():
                worst = np.argsort(self.ranks(nests))[::-1][:n_abandon]
                for i in worst:
                    if self.finished():
                        break
                    lead = self.leader()
                    p1, p2 = self.rng.choice(len(nests), 2, replace=False)

                    def make_candidate():
                        r1, r2 = self.rng.random(), self.rng.random()
                        toward = (lead.x - nests[i].x) if lead is not None else 0.0
                        return reflect(nests[i].x + r1 * toward + r2 * (nests[p1].x - nests[p2].x))

                    nests[i] = self.evaluate(self.repair(make_candidate), "abandon")
            self.end_generation()
        return self.archive


class ICSNoOBL(ImprovedCuckooSearch):
    name = "ICS-noOBL"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_obl=False, **kwargs)


class ICSNoRepair(ImprovedCuckooSearch):
    name = "ICS-noRepair"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_repair=False, **kwargs)


ALGORITHMS = {"ICS": ImprovedCuckooSearch, "CS": CuckooSearch, "Random": RandomSearch,
              "Random-MACs": StratifiedRandomSearch, "NSGA-II": NSGA2,
              "ICS-noOBL": ICSNoOBL, "ICS-noRepair": ICSNoRepair}
MAIN_ALGORITHMS = ["ICS", "CS", "Random", "Random-MACs", "NSGA-II"]
ABLATIONS = ["ICS-noOBL", "ICS-noRepair"]
