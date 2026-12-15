"""Аналітичні запити до бази результатів та графіки для звіту."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .storage import ExperimentDB


def runs() -> pd.DataFrame:
    """Усі запуски пошуку з гіпероб'ємом останнього покоління."""
    return ExperimentDB().query("""
        SELECT r.run_id, r.experiment, r.algorithm, r.seed, r.budget, r.status, g.hv AS final_hv,
               g.n_trained, g.n_evaluated, g.archive_size, g.elapsed_s
        FROM dim_run r
        LEFT JOIN fact_generation g ON g.run_id = r.run_id
             AND g.generation = (SELECT MAX(generation) FROM fact_generation WHERE run_id = r.run_id)
        ORDER BY r.run_id""")


def convergence(experiment: str) -> pd.DataFrame:
    """Гіпероб'єм після кожного покоління для всіх запусків експерименту."""
    return ExperimentDB().query("""
        SELECT r.algorithm, r.seed, g.run_id, g.generation, g.n_trained, g.hv
        FROM fact_generation g JOIN dim_run r USING(run_id)
        WHERE r.experiment = ? ORDER BY g.run_id, g.generation""", (experiment,))


def pareto_front(run_id: int) -> pd.DataFrame:
    return ExperimentDB().query("""
        SELECT a.arch_key, a.arch_short, p.val_bacc, a.params, a.macs, a.model_kb_int8, p.latency_ms
        FROM pareto_member p JOIN dim_architecture a USING(arch_key)
        WHERE p.run_id = ? ORDER BY a.macs""", (run_id,))


def final_results(run_id: int) -> pd.DataFrame:
    """Результати фінального навчання: середнє та std по seed."""
    df = ExperimentDB().query("""
        SELECT f.dataset_id, a.arch_key, a.arch_short, a.params, a.macs, a.model_kb_int8,
               f.test_bacc, f.test_f1, f.test_acc, f.latency_ms
        FROM fact_final f JOIN dim_architecture a USING(arch_key)
        WHERE f.run_id = ?""", (run_id,))
    return (df.groupby(["dataset_id", "arch_key", "arch_short", "params", "macs", "model_kb_int8"])
            .agg(test_bacc=("test_bacc", "mean"), test_bacc_std=("test_bacc", "std"),
                 test_f1=("test_f1", "mean"), test_acc=("test_acc", "mean"),
                 latency_ms=("latency_ms", "mean"), n_seeds=("test_bacc", "size"))
            .reset_index().sort_values(["dataset_id", "macs"]))


def hv_at_budget(conv: pd.DataFrame, budget: int) -> dict:
    """HV кожного запуску після `budget` навчених мереж (лінійна інтерполяція)."""
    return {alg: [float(np.interp(budget, g.n_trained, g.hv)) for _, g in group.groupby("run_id")]
            for alg, group in conv.groupby("algorithm")}


def compare_table(experiment: str, budgets=(10, 15, 20, 25, 30, 40, 50, 60)) -> pd.DataFrame:
    """HV (середнє ± std) на різних бюджетах і p-value тесту Манна-Вітні «ICS краще за інший»."""
    conv = convergence(experiment)
    rows = []
    for b in budgets:
        if b > conv.n_trained.max():
            continue
        hv = hv_at_budget(conv, b)
        row = {"budget": b}
        for alg, values in hv.items():
            row[alg] = f"{np.mean(values):.3f} ± {np.std(values):.3f}"
        for alg in hv:
            if alg != "ICS":
                row[f"p (ICS > {alg})"] = round(mannwhitneyu(hv["ICS"], hv[alg], alternative="greater").pvalue, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def search_behaviour(experiment: str) -> pd.DataFrame:
    """Скільки разів алгоритм пропонував повтори та мережі, що порушують обмеження."""
    return ExperimentDB().query("""
        SELECT r.algorithm, COUNT(*) AS proposed, SUM(e.cached) AS repeats, SUM(1 - e.feasible) AS infeasible,
               ROUND(MAX(e.val_bacc), 3) AS best_val_bacc
        FROM fact_evaluation e JOIN dim_run r USING(run_id)
        WHERE r.experiment = ? GROUP BY r.algorithm""", (experiment,))


def plot_convergence(experiment: str):
    """Середній гіпероб'єм ± std залежно від кількості навчених мереж."""
    conv = convergence(experiment)
    grid = np.linspace(conv.groupby("run_id").n_trained.min().max(), conv.n_trained.max(), 60)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for alg, group in conv.groupby("algorithm"):
        curves = np.array([np.interp(grid, g.n_trained, g.hv) for _, g in group.groupby("run_id")])
        mean, std = curves.mean(0), curves.std(0)
        ax.plot(grid, mean, label=alg, lw=2)
        ax.fill_between(grid, mean - std, mean + std, alpha=0.15)
    ax.set(xlabel="Кількість навчених мереж", ylabel="Гіпероб'єм (HV)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
