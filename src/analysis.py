"""Аналітичні запити до бази результатів, статистичні тести та графіки для звіту."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .cuckoo import ABLATIONS, MAIN_ALGORITHMS
from .storage import ExperimentDB

# основна метрика порівняння алгоритмів, зафіксована до запуску: площа під кривою гіпероб'єму
# (середній HV після 1, 2, ..., budget навчених мереж), тобто AUC кривої HV, нормована на бюджет
MAIN_METRIC = "auc_hv"


def runs(experiment=None) -> pd.DataFrame:
    """Завершені запуски пошуку."""
    sql = "SELECT * FROM dim_run WHERE status = 'finished'" + (" AND experiment = ?" if experiment else "")
    return ExperimentDB().query(sql + " ORDER BY run_id", (experiment,) if experiment else ())


def hv_curves(experiment: str) -> pd.DataFrame:
    """Гіпероб'єм після кожної навченої мережі (1..budget) для кожного запуску: рядок = запуск."""
    db = ExperimentDB()
    ev = db.query("""SELECT r.run_id, r.algorithm, r.seed, r.budget, e.n_trained, e.hv
                     FROM fact_evaluation e JOIN dim_run r USING(run_id)
                     WHERE r.experiment = ? AND r.status = 'finished' ORDER BY e.eval_id""", (experiment,))
    rows = []
    for (run_id, alg, seed, budget), g in ev.groupby(["run_id", "algorithm", "seed", "budget"]):
        last = g.groupby("n_trained").hv.last()          # HV після k-ї навченої мережі
        curve = last.reindex(range(1, budget + 1)).ffill().fillna(0.0).to_numpy()
        rows.append({"run_id": run_id, "algorithm": alg, "seed": seed, "curve": curve})
    return pd.DataFrame(rows)


def run_metrics(experiment: str) -> pd.DataFrame:
    """Для кожного запуску: AUC кривої HV, HV на бюджетах 10/20/30/60, час пошуку, повтори, порушення обмежень."""
    curves = hv_curves(experiment)
    beh = ExperimentDB().query("""
        SELECT r.run_id, r.search_time_s, COUNT(*) AS proposed, SUM(e.cached) AS repeats,
               SUM(1 - e.feasible) AS infeasible
        FROM fact_evaluation e JOIN dim_run r USING(run_id)
        WHERE r.experiment = ? AND r.status = 'finished' GROUP BY r.run_id""", (experiment,))
    out = []
    for r in curves.itertuples():
        c = r.curve
        row = {"run_id": r.run_id, "algorithm": r.algorithm, "seed": r.seed, "auc_hv": float(c.mean())}
        for b in (10, 20, 30, len(c)):
            row[f"hv@{b}"] = float(c[min(b, len(c)) - 1])
        out.append(row)
    return pd.DataFrame(out).merge(beh, on="run_id")


def paired_test(m: pd.DataFrame, a: str, b: str, metric=MAIN_METRIC):
    """Однобічний критерій Вілкоксона для парних повторів (однаковий seed): «a краще за b»."""
    x = m[m.algorithm == a].set_index("seed")[metric]
    y = m[m.algorithm == b].set_index("seed")[metric]
    common = x.index.intersection(y.index)
    d = (x[common] - y[common]).to_numpy()
    if len(common) < 2 or np.allclose(d, 0):
        return float("nan"), len(common), float(np.mean(d)) if len(d) else float("nan")
    return float(wilcoxon(x[common], y[common], alternative="greater").pvalue), len(common), float(d.mean())


def compare_table(experiment: str, algorithms=None, reference="ICS") -> pd.DataFrame:
    """Середнє ± std метрик кожного алгоритму і p-value «ICS краще» для основної метрики та HV@budget."""
    m = run_metrics(experiment)
    algorithms = [a for a in (algorithms or MAIN_ALGORITHMS + ABLATIONS) if a in set(m.algorithm)]
    budget_col = [c for c in m.columns if c.startswith("hv@")][-1]
    rows = []
    for a in algorithms:
        g = m[m.algorithm == a]
        row = {"алгоритм": a, "повторів": len(g)}
        for c in ["auc_hv", "hv@10", "hv@20", "hv@30", budget_col]:
            row[c] = f"{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}"
        row["час, хв"] = f"{g.search_time_s.mean() / 60:.0f}"
        row["повтори"] = f"{g.repeats.mean():.1f}"
        row["порушення"] = f"{g.infeasible.mean():.1f}"
        if a != reference:
            p, n, diff = paired_test(m, reference, a)
            row["p, AUC"] = round(p, 4)
            row["різниця AUC"] = round(diff, 4)
            p2, _, _ = paired_test(m, reference, a, budget_col)
            row[f"p, {budget_col}"] = round(p2, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_convergence(experiment: str, algorithms=None, title=None):
    """Середній гіпероб'єм ± std залежно від кількості навчених мереж."""
    curves = hv_curves(experiment)
    algorithms = [a for a in (algorithms or MAIN_ALGORITHMS) if a in set(curves.algorithm)]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for alg in algorithms:
        c = np.stack(curves[curves.algorithm == alg].curve.to_numpy())
        x = np.arange(1, c.shape[1] + 1)
        ax.plot(x, c.mean(0), label=alg, lw=2)
        ax.fill_between(x, c.mean(0) - c.std(0), c.mean(0) + c.std(0), alpha=0.12)
    ax.set(xlabel="Кількість навчених мереж", ylabel="Гіпероб'єм (HV)", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def pareto_front(run_id: int) -> pd.DataFrame:
    return ExperimentDB().query("""
        SELECT a.arch_key, a.arch_short, p.val_bacc, a.params, a.macs, a.model_kb_int8, p.latency_ms
        FROM pareto_member p JOIN dim_architecture a USING(arch_key)
        WHERE p.run_id = ? ORDER BY a.macs""", (run_id,))


def final_table(experiment: str, dataset: str, class_name: str = None) -> pd.DataFrame:
    """Моделі, вибрані за validation (по одній на метод + базові): середнє ± std за seed на відкладеній
    вибірці (synth) або тесті (NEU), а також значення вибраного чекпойнта."""
    db = ExperimentDB()
    ch = db.query("SELECT * FROM final_choice WHERE experiment=? AND dataset_id=?", (experiment, dataset))
    fin = db.query("SELECT * FROM fact_final WHERE experiment=? AND dataset_id=? AND model_name NOT LIKE '%@lr%'",
                   (experiment, dataset))
    classes = json.loads(db.query("SELECT classes_json FROM dim_dataset WHERE dataset_id=?", (dataset,))
                         .classes_json[0])
    k = classes.index(class_name) if class_name in classes else None
    hold = fin.holdout_bacc.notna().any()
    pre = "holdout" if hold else "test"
    rows = []
    for c in ch.itertuples():
        g = fin[fin.model_name == c.model_name]
        sel = g[g.seed == c.seed].iloc[0]
        rec = np.array([json.loads(r) for r in g.recall_json])
        row = {"метод": c.method, "модель": c.model_name.replace("arch:", "")[:10],
               "параметрів": int(g.params.iloc[0]), "MACs, млн": round(g.macs.iloc[0] / 1e6, 2),
               "val bacc": f"{g.val_bacc.mean():.3f}",
               "bacc": f"{g[f'{pre}_bacc'].mean():.3f} ± {g[f'{pre}_bacc'].std(ddof=1):.3f}",
               "macro-F1": f"{g[f'{pre}_f1'].mean():.3f} ± {g[f'{pre}_f1'].std(ddof=1):.3f}",
               "bacc вибр. чекпойнта": round(float(sel[f"{pre}_bacc"]), 3)}
        if k is not None:
            row[f"recall {class_name}"] = f"{rec[:, k].mean():.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def deploy_table(experiment: str) -> pd.DataFrame:
    return ExperimentDB().query("SELECT * FROM fact_deploy WHERE experiment=?", (experiment,))


def finalists(experiment: str) -> pd.DataFrame:
    return ExperimentDB().query("""
        SELECT c.method, c.rank, c.model_name, c.proxy_val_bacc, c.params, c.macs, a.arch_short
        FROM final_candidate c LEFT JOIN dim_architecture a USING(arch_key)
        WHERE c.experiment=? ORDER BY c.method, c.rank""", (experiment,))
